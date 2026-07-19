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
    input_size : tuple of int
        (width, height) of the model input.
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
        input_size: Tuple[int, int] = (256, 192),
        num_keypoints: int = 17,
        conf_threshold: float = 0.3,
    ) -> None:
        self.backend = backend
        self.device = device
        self.input_size = input_size  # (W, H)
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

        The predicted coordinate is the argmax of the softmax.
        """
        h_img, w_img = frame.shape[:2]

        # Crop to bounding box
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w_img, x2)
            y2 = min(h_img, y2)
            crop = frame[y1:y2, x1:x2]
        else:
            x1, y1 = 0, 0
            x2, y2 = w_img, h_img
            crop = frame

        crop_h, crop_w = crop.shape[:2]
        if crop_h == 0 or crop_w == 0:
            return np.zeros((self.num_keypoints, 3), dtype=np.float32)

        # Preprocess: resize, normalise, transpose to NCHW
        inp_w, inp_h = self.input_size
        resized = cv2.resize(crop, (inp_w, inp_h))
        blob = resized.astype(np.float32) / 255.0
        # ImageNet normalisation
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        blob = (blob - mean) / std
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]  # (1, 3, H, W)

        # ONNX inference
        input_name = self._ort_session.get_inputs()[0].name
        outputs = self._ort_session.run(None, {input_name: blob})

        # Decode SimCC outputs
        if len(outputs) == 2:
            simcc_x, simcc_y = outputs  # (1, 17, Lx), (1, 17, Ly)
            keypoints = self._decode_simcc(
                simcc_x[0], simcc_y[0], inp_w, inp_h
            )
        elif len(outputs) == 1 and outputs[0].shape[-1] == 3:
            # Direct keypoint output (x, y, conf)
            keypoints = outputs[0][0]  # (17, 3)
        else:
            # Fallback: try to interpret as heatmap
            logger.warning("Unexpected ONNX output shape; returning zeros.")
            return np.zeros((self.num_keypoints, 3), dtype=np.float32)

        # Map coordinates back to original frame
        scale_x = crop_w / inp_w
        scale_y = crop_h / inp_h
        keypoints[:, 0] = keypoints[:, 0] * scale_x + x1
        keypoints[:, 1] = keypoints[:, 1] * scale_y + y1

        return keypoints.astype(np.float32)

    @staticmethod
    def _decode_simcc(
        simcc_x: np.ndarray,
        simcc_y: np.ndarray,
        input_w: int,
        input_h: int,
        simcc_split_ratio: float = 2.0,
    ) -> np.ndarray:
        """
        Decode SimCC logits to keypoint coordinates.

        SimCC represents each coordinate as a 1-D classification over
        a discretised axis.  The predicted coordinate is:
            coord = argmax(softmax(logits)) / split_ratio

        Parameters
        ----------
        simcc_x : (17, Lx) logits for X axis.
        simcc_y : (17, Ly) logits for Y axis.

        Returns
        -------
        np.ndarray
            Shape (17, 3) — [x, y, confidence].
        """
        num_kps = simcc_x.shape[0]
        keypoints = np.zeros((num_kps, 3), dtype=np.float32)

        for k in range(num_kps):
            # Softmax for confidence
            x_logits = simcc_x[k]
            y_logits = simcc_y[k]

            x_exp = np.exp(x_logits - x_logits.max())
            x_probs = x_exp / x_exp.sum()
            y_exp = np.exp(y_logits - y_logits.max())
            y_probs = y_exp / y_exp.sum()

            x_idx = np.argmax(x_probs)
            y_idx = np.argmax(y_probs)

            # Confidence = geometric mean of max probs
            conf = np.sqrt(x_probs[x_idx] * y_probs[y_idx])

            # Convert from SimCC bin index to pixel coordinate
            keypoints[k, 0] = x_idx / simcc_split_ratio
            keypoints[k, 1] = y_idx / simcc_split_ratio
            keypoints[k, 2] = conf

        return keypoints

    def warmup(self) -> None:
        """Warm up the model with a dummy input."""
        inp_w, inp_h = self.input_size
        dummy = np.zeros((inp_h * 2, inp_w * 2, 3), dtype=np.uint8)
        self.estimate(dummy)
        logger.info("Pose estimator warmup complete.")
