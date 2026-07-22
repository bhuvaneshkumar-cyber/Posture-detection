"""
poseguard.models.pipeline
=========================
End-to-end PoseGuard inference pipeline.

Orchestrates:
  Frame → YOLO11 Detection → RTMPose Estimation → OneEuro Smoothing
  → Biomechanical Analysis → GA-PQNet Assessment
  → Explainable Feedback → Visualization

All components operate on the same COCO-17 skeleton representation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from ..data_conversion.skeleton_mapper import get_adjacency_matrix
from ..biomechanics.feature_extractor import BiomechanicalFeatureExtractor
from ..feedback.feedback_engine import FeedbackEngine, PostureFeedback
from ..utils import visualization as viz

logger = logging.getLogger(__name__)


@dataclass
class FrameResult:
    """Result of processing a single frame."""
    # Detection
    bbox: Optional[Tuple[int, int, int, int]] = None
    detection_conf: float = 0.0
    # Pose estimation
    keypoints: Optional[np.ndarray] = None   # (17, 3) raw
    keypoints_smooth: Optional[np.ndarray] = None  # (17, 3) smoothed
    # Biomechanics
    biomech_features: Optional[np.ndarray] = None  # (57,)
    joint_angles: Optional[Dict[str, float]] = None
    exercise_id: int = 0
    exercise_name: str = "unknown"
    # Posture assessment
    quality_score: float = 0.0
    uncertainty: float = 1.0
    joint_attention: Optional[np.ndarray] = None  # (17,)
    # Feedback
    feedback: Optional[PostureFeedback] = None
    # Timing
    latency_ms: float = 0.0
    fps: float = 0.0


class PoseGuardPipeline:
    """
    End-to-end real-time posture monitoring pipeline.

    Parameters
    ----------
    detector : PersonDetector or None
    pose_estimator : RTMPoseEstimator or None
    smoother : KeypointSmoother or None
    reference_poses : dict or None
        Maps exercise_id → reference keypoints (17, 3).
    exercise_names : list of str or None
        Exercise class names.
    active_exercise_id : int
        The currently selected exercise ID to evaluate against.
    device : str
        Inference device.
    """

    def __init__(
        self,
        detector=None,
        pose_estimator=None,
        smoother=None,
        gapqnet=None,
        reference_poses: Optional[Dict[int, np.ndarray]] = None,
        exercise_names: Optional[List[str]] = None,
        active_exercise_id: int = 0,
        device: str = "cuda:0",
        strict_feedback: bool = False,
    ) -> None:
        self.detector = detector
        self.pose_estimator = pose_estimator
        self.smoother = smoother
        self.gapqnet = gapqnet
        self.reference_poses = reference_poses or {}
        self.exercise_names = exercise_names or []
        self.active_exercise_id = active_exercise_id
        requested_device = torch.device(device)
        if requested_device.type == "cuda" and not torch.cuda.is_available():
            logger.warning("Requested device %s is unavailable; falling back to CPU.", device)
            requested_device = torch.device("cpu")
        self.device = str(requested_device)
        self.strict_feedback = strict_feedback

        # Sub-components
        self.biomech_extractor = BiomechanicalFeatureExtractor()
        self.feedback_engine = FeedbackEngine()

        # Adjacency matrix for GNN
        self.adj = get_adjacency_matrix()
        self.adj_tensor = torch.from_numpy(self.adj).float()
        self.adj_tensor = self.adj_tensor.to(self.device)
        if isinstance(self.gapqnet, torch.nn.Module):
            self.gapqnet = self.gapqnet.to(self.device)

        # Latches so the missing-reference warning fires at most once per
        # pipeline instance (instead of every frame).
        self._warned_missing_ref: bool = False
        self._warned_multiple_persons: bool = False
        self._warned_invalid_pose: bool = False

        # FPS counter
        self._frame_times: List[float] = []

    def process_frame(
        self,
        frame: np.ndarray,
        visualize: bool = True,
    ) -> Tuple[FrameResult, Optional[np.ndarray]]:
        """
        Process a single video frame through the full pipeline.

        Parameters
        ----------
        frame : np.ndarray
            BGR image (H, W, 3).
        visualize : bool
            Whether to produce an annotated output frame.

        Returns
        -------
        vis_frame : np.ndarray or None
            Annotated frame (if visualize=True).
        result : dict
            All intermediate and final results as a dictionary.
        """
        t_start = time.perf_counter()
        result = FrameResult()
        result.exercise_id = self.active_exercise_id
        if result.exercise_id < len(self.exercise_names):
            result.exercise_name = self.exercise_names[result.exercise_id]
        h, w = frame.shape[:2]

        # ── 1. Human Detection ──────────────────────────────────
        if self.detector is not None:
            if hasattr(self.detector, "detect"):
                try:
                    dets = self.detector.detect(frame, max_persons=10)
                except TypeError:
                    dets = self.detector.detect(frame)
                if dets and len(dets) > 1 and not self._warned_multiple_persons:
                    logger.warning(
                        "Detected %d people; processing the highest-confidence person only.",
                        len(dets),
                    )
                    self._warned_multiple_persons = True
                selected = dets[0] if dets else None
                bbox = selected.get("bbox") if isinstance(selected, dict) else selected
                if isinstance(selected, dict):
                    result.detection_conf = float(selected.get("confidence", 0.0))
            elif hasattr(self.detector, "detect_single"):
                bbox = self.detector.detect_single(frame)
            else:
                bbox = None

            if bbox is not None:
                result.bbox = bbox
                if result.detection_conf == 0.0:
                    result.detection_conf = 1.0
            else:
                # No person detected
                t_end = time.perf_counter()
                result.latency_ms = (t_end - t_start) * 1000
                vis_frame = frame if not visualize else frame.copy()
                return vis_frame, result.__dict__

        # ── 2. Pose Estimation ──────────────────────────────────
        if self.pose_estimator is not None:
            raw_kps = self.pose_estimator.estimate(frame, result.bbox)
            # Some estimators return one pose per detected person.
            if isinstance(raw_kps, (list, tuple)) or (
                isinstance(raw_kps, np.ndarray) and raw_kps.ndim == 3
            ):
                if len(raw_kps) > 1 and not self._warned_multiple_persons:
                    logger.warning(
                        "Pose estimator returned %d people; processing the first pose only.",
                        len(raw_kps),
                    )
                    self._warned_multiple_persons = True
                raw_kps = raw_kps[0] if len(raw_kps) > 0 else None
            if raw_kps is None:
                return self._early_result(frame, result, t_start, visualize)
            raw_kps = np.asarray(raw_kps, dtype=np.float32)
            if raw_kps.shape != (17, 3) or not np.isfinite(raw_kps).all():
                if not self._warned_invalid_pose:
                    logger.warning("Pose estimator returned an invalid COCO-17 pose; frame skipped.")
                    self._warned_invalid_pose = True
                return self._early_result(frame, result, t_start, visualize)
            result.keypoints = raw_kps

            # Smooth
            if self.smoother is not None:
                smoothed = self.smoother.smooth(raw_kps)
                result.keypoints_smooth = smoothed
            else:
                result.keypoints_smooth = raw_kps.copy()
        else:
                return self._early_result(frame, result, t_start, visualize)

        kps = result.keypoints_smooth

        # ── 3. Biomechanical Analysis ───────────────────────────
        result.biomech_features = self.biomech_extractor.extract(kps, w, h)
        from ..biomechanics.angles import compute_all_joint_angles
        result.joint_angles = compute_all_joint_angles(kps)



        # ── 4. GA-PQNet Posture Assessment ──────────────────────
        if self.gapqnet is not None:
            from .gapqnet import build_node_features
            node_feats = build_node_features(kps, result.biomech_features)
            node_tensor = torch.from_numpy(node_feats).float().unsqueeze(0)
            ex_tensor = torch.tensor([max(0, result.exercise_id)], dtype=torch.long)

            if self.device.startswith("cuda"):
                node_tensor = node_tensor.to(self.device)
                ex_tensor = ex_tensor.to(self.device)

            with torch.no_grad():
                out = self.gapqnet.predict_with_uncertainty(
                    node_tensor, self.adj_tensor, ex_tensor
                )

            result.quality_score = float(out["quality_score"][0, 0].cpu())
            result.uncertainty = float(out["total_uncertainty"][0, 0].cpu())
            result.joint_attention = out["joint_attention"][0].cpu().numpy()

        # ── 5. Explainable Feedback ─────────────────────────────
        if result.joint_attention is not None and result.exercise_id >= 0:
            ref_kps = self.reference_poses.get(result.exercise_id)
            if ref_kps is not None:
                result.feedback = self.feedback_engine.generate_feedback(
                    current_keypoints=kps,
                    reference_keypoints=ref_kps,
                    attention_weights=result.joint_attention,
                    quality_score=result.quality_score,
                    uncertainty=result.uncertainty,
                    exercise_name=result.exercise_name,
                )
            else:
                if self.strict_feedback:
                    raise ValueError(
                        f"No reference pose for exercise_id="
                        f"{result.exercise_id} ('{result.exercise_name}'). "
                        f"Pass reference_poses={{...}} or set "
                        f"strict_feedback=False to allow placeholder feedback."
                    )
                if not self._warned_missing_ref:
                    logger.warning(
                        "No reference pose for exercise_id=%d; using "
                        "placeholder feedback. Set reference_poses[exercise_id] "
                        "to enable corrective guidance.",
                        result.exercise_id,
                    )
                    self._warned_missing_ref = True
                from ..feedback.feedback_engine import PostureFeedback
                result.feedback = PostureFeedback(
                    quality_score=result.quality_score,
                    confidence=max(0.0, 1.0 - result.uncertainty),
                    exercise_name=result.exercise_name,
                    issues=[],
                    overall_summary=(
                        f"Posture scored {result.quality_score:.0%} "
                        f"(no reference for '{result.exercise_name}')"
                    ),
                )

        # ── Timing ──────────────────────────────────────────────
        t_end = time.perf_counter()
        result.latency_ms = (t_end - t_start) * 1000

        self._frame_times.append(result.latency_ms)
        if len(self._frame_times) > 100:
            self._frame_times = self._frame_times[-100:]
        result.fps = 1000.0 / max(np.mean(self._frame_times), 1e-6)

        # ── 7. Visualization ────────────────────────────────────
        vis_frame = frame if not visualize else self._render(frame, result)

        return vis_frame, result.__dict__

    def _early_result(
        self,
        frame: np.ndarray,
        result: FrameResult,
        t_start: float,
        visualize: bool,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Finish a frame that cannot produce a valid pose assessment."""
        result.latency_ms = (time.perf_counter() - t_start) * 1000
        vis_frame = frame if not visualize else frame.copy()
        return vis_frame, result.__dict__

    def _render(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Render all overlays onto the frame."""
        canvas = frame.copy()

        # Draw bounding box
        if result.bbox is not None:
            canvas = viz.draw_bbox(
                canvas, result.bbox, "Person", result.detection_conf
            )

        # Draw skeleton
        if result.keypoints_smooth is not None:
            canvas = viz.draw_skeleton(canvas, result.keypoints_smooth)

        # Draw attention heatmap
        if result.joint_attention is not None and result.keypoints_smooth is not None:
            canvas = viz.draw_attention_heatmap(
                canvas, result.keypoints_smooth, result.joint_attention
            )

        # Draw quality bar
        canvas = viz.draw_quality_bar(canvas, result.quality_score)

        # Draw feedback panel
        if result.feedback is not None and result.feedback.issues:
            feedback_items = [
                {
                    "joint": item.joint,
                    "severity": item.severity,
                    "correction": item.correction,
                }
                for item in result.feedback.issues
            ]
            canvas = viz.draw_feedback_panel(canvas, feedback_items)

        # Draw FPS and exercise info
        info_text = (
            f"FPS: {result.fps:.1f} | "
            f"Exercise: {result.exercise_name} | "
            f"Latency: {result.latency_ms:.1f}ms"
        )
        h = canvas.shape[0]
        cv2.putText(
            canvas, info_text, (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
        )

        return canvas

    def reset(self) -> None:
        """Reset all stateful components."""
        if self.smoother is not None:
            self.smoother.reset()

        self.biomech_extractor.reset()
        self._frame_times.clear()
