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
- The callable never raises and never returns None: detection or pose
  failures yield an all-zero-confidence (17, 3) array, because
  convert_mendeley_yoga's inner loop checks ``np.shape(kps) == (17, 3)``
  and otherwise falls back to "no keypoints" bookkeeping.
- Detection is optional. For a curated single-person dataset like Mendeley
  Yoga (256x256 images already framed on one person), YOLO mostly
  re-derives a box that is nearly the whole image, so it costs a model
  load and inference per image for little gain — and a detector miss
  (common on inverted asanas) would otherwise discard the sample outright.
  Hence ``use_detector=False`` to skip it entirely, and
  ``fallback_full_frame=True`` (the default) to fall back to the full frame
  rather than losing the image when detection fails.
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
    use_detector: bool = True,
    fallback_full_frame: bool = True,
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
    use_detector : bool
        Run YOLO person detection to find the crop box. Set False for
        datasets that are already tight single-person crops (the Mendeley
        yoga images are 256x256 and framed on one person) -- the whole
        image is then handed straight to RTMPose, which skips a model load
        and roughly halves conversion time.
    fallback_full_frame : bool
        When the detector finds no person, still run RTMPose on the full
        frame instead of giving up on the image. On curated single-person
        datasets a detector miss is far more likely than a genuinely
        empty image -- YOLO is trained on upright people and misses
        inverted asanas such as Sarvangasana -- and dropping those samples
        silently biases the training set against exactly the poses the
        model most needs to learn.

    Returns
    -------
    callable
        A function taking a BGR np.ndarray image and returning a
        (17, 3) [x, y, confidence] keypoint array. Returns an
        all-zero-confidence array (not None) when no keypoints could be
        produced, so the caller's shape check still passes and the sample
        is recorded as "no usable keypoints" rather than raising.
    """
    if not rtmpose_checkpoint:
        raise ValueError(
            "rtmpose_checkpoint is required. Point it at your RTMPose-m "
            "weights (.onnx for backend='onnx', .pth for backend='mmpose')."
        )

    detector = None
    if use_detector:
        logger.info("Loading PersonDetector (%s) on %s", detector_weights, device)
        detector = PersonDetector(
            model_name=detector_weights,
            conf_threshold=detector_conf,
            device=device,
        )
    else:
        logger.info("Detector disabled -- RTMPose will run on the full frame.")

    logger.info("Loading RTMPoseEstimator (%s backend) on %s", rtmpose_backend, device)
    pose_estimator = RTMPoseEstimator(
        config_path=rtmpose_config,
        checkpoint_path=rtmpose_checkpoint,
        backend=rtmpose_backend,
        device=device,
    )

    # _extract swallows per-image errors, so a model that cannot run at all must
    # fail here rather than turn the whole dataset into empty keypoints.
    pose_estimator.warmup()

    stats = {"frames": 0, "no_person": 0, "full_frame_fallback": 0, "errors": 0}

    def _extract(image: np.ndarray) -> np.ndarray:
        stats["frames"] += 1
        if image is None or getattr(image, "size", 0) == 0:
            stats["errors"] += 1
            return _EMPTY_KEYPOINTS.copy()

        h, w = image.shape[:2]
        full_frame_bbox = (0, 0, w, h)

        bbox = full_frame_bbox
        if detector is not None:
            try:
                detected = detector.detect_single(image)
            except Exception as e:
                logger.warning("Person detection failed: %s", e)
                detected = None

            if detected is None:
                stats["no_person"] += 1
                if not fallback_full_frame:
                    return _EMPTY_KEYPOINTS.copy()
                stats["full_frame_fallback"] += 1
            else:
                bbox = detected

        try:
            return pose_estimator.estimate(image, bbox)
        except Exception as e:
            logger.warning("Pose estimation failed: %s", e)
            stats["errors"] += 1
            return _EMPTY_KEYPOINTS.copy()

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
