"""
poseguard.models.pose_estimator
===============================
RTMPose-m pose estimator wrapper with SimCC decoding.

Design Philosophy
-----------------
RTMPose reformulates keypoint localisation as 1-D classification
(SimCC — Li et al., ECCV 2022).  For each keypoint, the network
predicts two independent probability distributions over X and Y
coordinates, yielding sub-pixel precision without heatmap
deconvolution.

This wrapper provides two inference paths:
  1. **MMPose path** (full RTMPose via mmpose + mmengine) — for
     training, fine-tuning, and research evaluation.
  2. **ONNX path** — for optimised deployment without MMPose deps.

References
----------
- RTMPose: Jiang et al., "RTMPose: Real-Time Multi-Person Pose
  Estimation based on MMPose," arXiv 2303.07399, 2023.
- SimCC: Li et al., "SimCC: A Simple Coordinate Classification
  Perspective for Human Pose Estimation," ECCV 2022.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Try MMPose (research path) ──────────────────────────────────────
_HAS_MMPOSE = False
try:
    from mmpose.apis import init_model as mmpose_init_model
    from mmpose.apis import inference_topdown as mmpose_inference

    _HAS_MMPOSE = True
except ImportError:
    pass

# ── Try ONNX Runtime (deployment path) ──────────────────────────────
_HAS_ORT = False
try:
    import onnxruntime as ort

    _HAS_ORT = True
except ImportError:
    pass


class RTMPoseEstimator:
    """
    Top-down pose estimator using RTMPose with SimCC decoding.

    Parameters
    ----------
    config_path : str
        Path to MMPose config file (for MMPose backend).
    checkpoint_path : str
        Path to model weights (.pth for MMPose, .onnx for ONNX).
    backend : str
        Inference backend: 'mmpose' or 'onnx'.
    device : str
        Inference device.
    num_keypoints : int
        Number of keypoints to predict (default: 17 for COCO).
    conf_threshold : float
        Minimum keypoint confidence for downstream processing.
    """

    def __init__(
        self,
        config_path: str = "",
        checkpoint_path: str = "",
        backend: str = "onnx",
        device: str = "cuda:0",
        num_keypoints: int = 17,
        conf_threshold: float = 0.3,
    ) -> None:
        self.backend = backend
        self.device = device
        self.input_size = (192, 256)  # (W, H); RTMPose "256x192" is H x W
        self.num_keypoints = num_keypoints
        self.conf_threshold = conf_threshold
        self.model = None
        self._ort_session = None

        if backend == "mmpose":
            if not _HAS_MMPOSE:
                raise ImportError(
                    "mmpose is required for the MMPose backend. "
                    "Install with: pip install openmim && mim install mmpose"
                )
            logger.info("Loading RTMPose via MMPose: %s", checkpoint_path)
            self.model = mmpose_init_model(
                config_path, checkpoint_path, device=device
            )

        elif backend == "onnx":
            if not _HAS_ORT:
                raise ImportError(
                    "onnxruntime is required for the ONNX backend. "
                    "Install with: pip install onnxruntime-gpu"
                )
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "cuda" in device
                else ["CPUExecutionProvider"]
            )
            logger.info("Loading RTMPose ONNX: %s", checkpoint_path)
            self._ort_session = ort.InferenceSession(
                checkpoint_path, providers=providers
            )
            # Trust the model over any config: NCHW, so shape is (_, 3, H, W).
            in_h, in_w = self._ort_session.get_inputs()[0].shape[2:]
            if isinstance(in_h, int) and isinstance(in_w, int):
                self.input_size = (in_w, in_h)

        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def estimate(
        self,
        frame: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """
        Estimate pose for a single person.

        Parameters
        ----------
        frame : np.ndarray
            Full BGR image (H, W, 3).
        bbox : (x1, y1, x2, y2) or None
            Person bounding box.  If None, uses the full frame.

        Returns
        -------
        np.ndarray
            Shape (17, 3) — [x, y, confidence] per keypoint,
            in the coordinate space of the original frame.
        """
        if self.backend == "mmpose":
            return self._estimate_mmpose(frame, bbox)
        elif self.backend == "onnx":
            return self._estimate_onnx(frame, bbox)
        else:
            raise RuntimeError(f"Backend not initialised: {self.backend}")

    def _estimate_mmpose(
        self,
        frame: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]],
    ) -> np.ndarray:
        """Inference via the full MMPose pipeline."""
        h, w = frame.shape[:2]

        if bbox is not None:
            x1, y1, x2, y2 = bbox
            # MMPose expects [x1, y1, x2, y2] bounding box
            bboxes = np.array([[x1, y1, x2, y2]], dtype=np.float32)
        else:
            bboxes = np.array([[0, 0, w, h]], dtype=np.float32)

        # MMPose inference_topdown expects a list of dicts with 'bbox'
        data_samples = mmpose_inference(
            self.model, frame, bboxes, bbox_format="xyxy"
        )

        if data_samples and len(data_samples) > 0:
            # Extract keypoints from the first (highest-confidence) result
            pred = data_samples[0].pred_instances
            keypoints = pred.keypoints[0]       # (17, 2)
            scores = pred.keypoint_scores[0]    # (17,)
            result = np.column_stack([keypoints, scores])  # (17, 3)
            return result.astype(np.float32)

        # Fallback: return zeros
        return np.zeros((self.num_keypoints, 3), dtype=np.float32)

    def _estimate_onnx(
        self,
        frame: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]],
    ) -> np.ndarray:
        """
        Inference via ONNX Runtime with manual SimCC decoding.

        The ONNX model outputs two logit tensors:
          simcc_x: (1, 17, W*simcc_split_ratio)
          simcc_y: (1, 17, H*simcc_split_ratio)

        Preprocessing mirrors MMPose's top-down pipeline (1.25x padded box,
        aspect-preserving affine crop, RGB); RTMPose was trained on exactly
        that, and accuracy drops if any of it is skipped.
        """
        h_img, w_img = frame.shape[:2]

        x1, y1, x2, y2 = bbox if bbox is not None else (0, 0, w_img, h_img)
        if x2 <= x1 or y2 <= y1:
            return np.zeros((self.num_keypoints, 3), dtype=np.float32)

        inp_w, inp_h = self.input_size
        scale = min(inp_w / (1.25 * (x2 - x1)), inp_h / (1.25 * (y2 - y1)))
        offset = np.array([
            inp_w / 2 - scale * (x1 + x2) / 2,
            inp_h / 2 - scale * (y1 + y2) / 2,
        ])
        warp = np.array([[scale, 0, offset[0]], [0, scale, offset[1]]])
        crop = cv2.warpAffine(frame, warp, (inp_w, inp_h))
        blob = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # ImageNet normalisation
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        blob = (blob - mean) / std
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]  # (1, 3, H, W)

        # ONNX inference
        input_name = self._ort_session.get_inputs()[0].name
        outputs = self._ort_session.run(None, {input_name: blob})

        # Decode SimCC outputs
        if len(outputs) == 2 and len(outputs[0].shape) == 3 and outputs[0].shape[-1] == 2:
            # MMPose exported ONNX with post-processing (keypoints, scores)
            # outputs[0]: (1, K, 2), outputs[1]: (1, K) or (1, K, 1)
            kpts = outputs[0][0]
            scores = outputs[1][0].flatten()
            keypoints = np.column_stack([kpts, scores])
        elif len(outputs) == 2:
            simcc_x, simcc_y = outputs  # (1, 17, Lx), (1, 17, Ly)
            keypoints = self._decode_simcc(simcc_x[0], simcc_y[0])
        elif len(outputs) == 1 and outputs[0].shape[-1] == 3:
            # Direct keypoint output (x, y, conf)
            keypoints = outputs[0][0]  # (17, 3)
        else:
            # Fallback: try to interpret as heatmap
            logger.warning("Unexpected ONNX output shape; returning zeros.")
            return np.zeros((self.num_keypoints, 3), dtype=np.float32)

        # Map coordinates back to original frame
        keypoints[:, :2] = (keypoints[:, :2] - offset) / scale

        return keypoints.astype(np.float32)

    @staticmethod
    def _decode_simcc(
        simcc_x: np.ndarray,
        simcc_y: np.ndarray,
        simcc_split_ratio: float = 2.0,
    ) -> np.ndarray:
        """
        Decode SimCC outputs, (17, Lx) and (17, Ly), to (17, 3) keypoints.

        Coordinate = argmax / split_ratio. Confidence is the raw peak value
        (the weaker axis), as in MMPose. Do not softmax it: the target is a
        Gaussian several bins wide, so a softmax peak stays far below the 0.3
        threshold used downstream even for a perfectly localised joint.
        """
        conf = np.minimum(simcc_x.max(axis=1), simcc_y.max(axis=1))
        return np.column_stack([
            simcc_x.argmax(axis=1) / simcc_split_ratio,
            simcc_y.argmax(axis=1) / simcc_split_ratio,
            np.clip(conf, 0.0, 1.0),
        ]).astype(np.float32)

    def warmup(self) -> None:
        """Warm up the model with a dummy input."""
        inp_w, inp_h = self.input_size
        dummy = np.zeros((inp_h * 2, inp_w * 2, 3), dtype=np.uint8)
        self.estimate(dummy)
        logger.info("Pose estimator warmup complete.")
