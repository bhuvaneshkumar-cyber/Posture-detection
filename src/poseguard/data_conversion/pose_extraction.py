"""
poseguard.data_conversion.pose_extraction
==========================================
Glue between the detection/pose models and convert_mendeley.py.

convert_mendeley_yoga() expects a single ``pose_extractor(image) -> (17,3)``
callable. The detection (``PersonDetector``, YOLO11-m) and pose estimation
(``RTMPoseEstimator``, RTMPose-m) pieces already exist and work — this file
just chains them, since nothing in the repo did that yet for the
conversion path (``pipeline.py`` does it for live inference, but that
class carries a lot of real-time-only state — smoothing, GA-PQNet,
feedback — that a one-shot batch converter doesn't need).

Usage (see the notebook cell below for the full wiring):

    from poseguard.data_conversion.pose_extraction import make_pose_extractor
    from poseguard.data_conversion.convert_mendeley import convert_mendeley_yoga

    pose_extractor = make_pose_extractor(
        detector_weights="yolo11m.pt",
        rtmpose_backend="onnx",
        rtmpose_checkpoint="/path/to/rtmpose-m.onnx",
        device="cuda:0",
    )
    stats = convert_mendeley_yoga(
        dataset_root=MENDELEY_ROOT,
        output_dir=output_dir,
        pose_extractor=pose_extractor,
    )

Notes
-----
- If no person is detected in a frame, the returned callable returns an
  all-zero-confidence (17, 3) array rather than None or raising, because
  convert_mendeley_yoga's inner loop checks ``kps.shape == (17, 3)`` and
  otherwise falls back to "no keypoints" bookkeeping (stats["no_detection"]
  is tracked separately by the caller based on the resulting num_kps==0
  case) — returning zeros keeps that path working without needing to
  modify convert_mendeley.py itself.
- This does NOT fine-tune RTMPose on yoga poses. It runs the existing
  COCO-pretrained RTMPose-m checkpoint as a pseudo-labeller, same as the
  module docstring in convert_mendeley.py describes ("pretrained
  RTMPose/YOLO-pose to extract pseudo-labels"). Pseudo-labels are noisier
  than human annotation — worth spot-checking a sample of the output
  before trusting it for a paper's numbers, not blocking for a first pass.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np

from ..models.detector import PersonDetector
from ..models.pose_estimator import RTMPoseEstimator

logger = logging.getLogger(__name__)

_EMPTY_KEYPOINTS = np.zeros((17, 3), dtype=np.float32)


def make_pose_extractor(
    detector_weights: str = "yolo11m.pt",
    detector_conf: float = 0.5,
    rtmpose_backend: str = "onnx",
    rtmpose_checkpoint: str = "",
    rtmpose_config: str = "",
    device: str = "cuda:0",
) -> Callable[[np.ndarray], np.ndarray]:
    """
    Build a ``pose_extractor(image) -> (17, 3)`` callable for
    ``convert_mendeley_yoga``, backed by the real YOLO11 + RTMPose-m
    pipeline instead of a stand-in.

    Parameters
    ----------
    detector_weights : str
        Ultralytics YOLO weights identifier or path (e.g. "yolo11m.pt").
    detector_conf : float
        Minimum person-detection confidence.
    rtmpose_backend : str
        "onnx" or "mmpose" — passed straight to RTMPoseEstimator.
    rtmpose_checkpoint : str
        Path to the RTMPose weights (.onnx for the onnx backend, .pth for
        mmpose). Required — there's no usable default checkpoint bundled.
    rtmpose_config : str
        MMPose config path (only needed for backend="mmpose").
    device : str
        Inference device, e.g. "cuda:0" or "cpu".

    Returns
    -------
    callable
        A function taking a BGR np.ndarray image and returning a
        (17, 3) [x, y, confidence] keypoint array. Returns an
        all-zero-confidence array (not None) when no person is detected,
        so the caller's shape check still passes and the sample is
        recorded as "no usable keypoints" rather than raising.
    """
    if not rtmpose_checkpoint:
        raise ValueError(
            "rtmpose_checkpoint is required. Point it at your RTMPose-m "
            "weights (.onnx for backend='onnx', .pth for backend='mmpose')."
        )

    logger.info("Loading PersonDetector (%s) on %s", detector_weights, device)
    detector = PersonDetector(
        model_name=detector_weights,
        conf_threshold=detector_conf,
        device=device,
    )

    logger.info("Loading RTMPoseEstimator (%s backend) on %s", rtmpose_backend, device)
    pose_estimator = RTMPoseEstimator(
        config_path=rtmpose_config,
        checkpoint_path=rtmpose_checkpoint,
        backend=rtmpose_backend,
        device=device,
    )

    stats = {"frames": 0, "no_person": 0}

    def _extract(image: np.ndarray) -> np.ndarray:
        stats["frames"] += 1
        bbox = detector.detect_single(image)
        if bbox is None:
            stats["no_person"] += 1
            return _EMPTY_KEYPOINTS.copy()
        return pose_estimator.estimate(image, bbox)

    _extract.stats = stats  # exposed so callers can log a summary afterwards
    return _extract


if __name__ == "__main__":
    # Minimal smoke test against a synthetic frame — confirms the wiring
    # imports and runs end to end, NOT that detection/pose accuracy is good.
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--rtmpose_checkpoint", type=str, required=True)
    parser.add_argument("--rtmpose_backend", type=str, default="onnx")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    extractor = make_pose_extractor(
        rtmpose_checkpoint=args.rtmpose_checkpoint,
        rtmpose_backend=args.rtmpose_backend,
        device=args.device,
    )
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    kps = extractor(dummy)
    print(f"Output shape: {kps.shape}, dtype: {kps.dtype}")
    print(f"Stats: {extractor.stats}")
