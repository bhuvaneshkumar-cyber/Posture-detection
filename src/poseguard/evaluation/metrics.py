"""
poseguard.evaluation.metrics
============================
Comprehensive evaluation metrics for pose estimation, exercise
recognition, and posture quality assessment.

Metrics Covered
---------------
  Pose Estimation: mAP, PCK, MPJPE
  Classification:  Accuracy, F1, ROC-AUC, Confusion Matrix
  Quality:         Angle Error, Quality Score Correlation
  System:          FPS, Latency, GPU Memory
"""

from __future__ import annotations

import time
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        roc_auc_score,
        confusion_matrix,
        classification_report,
    )
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


# ── Pose Estimation Metrics ─────────────────────────────────────────

def compute_pck(
    pred_keypoints: np.ndarray,
    gt_keypoints: np.ndarray,
    threshold: float = 0.2,
    normalise_by: str = "torso",
) -> Dict[str, float]:
    """
    Compute Percentage of Correct Keypoints (PCK).

    A keypoint is "correct" if the Euclidean distance to ground truth
    is within ``threshold × reference_length``.

    Parameters
    ----------
    pred_keypoints : np.ndarray
        Shape (N, 17, 2) or (N, 17, 3) — predicted keypoints.
    gt_keypoints : np.ndarray
        Shape (N, 17, 2) or (N, 17, 3) — ground truth.
    threshold : float
        PCK threshold (0.2 = PCK@0.2).
    normalise_by : str
        'torso' — normalise by torso length (PCK@0.2).
        'head' — normalise by head size (PCKh).
        'bbox' — normalise by bounding box diagonal.

    Returns
    -------
    dict
        'pck_overall': float, 'pck_per_joint': dict
    """
    N = pred_keypoints.shape[0]
    pred = pred_keypoints[:, :, :2]
    gt = gt_keypoints[:, :, :2]

    # Compute reference length for normalisation
    if normalise_by == "torso":
        # Torso = distance from mid-hip to mid-shoulder
        mid_hip_gt = (gt[:, 11] + gt[:, 12]) / 2.0
        mid_shoulder_gt = (gt[:, 5] + gt[:, 6]) / 2.0
        ref_length = np.linalg.norm(mid_shoulder_gt - mid_hip_gt, axis=-1)
    elif normalise_by == "head":
        # Head = distance from nose to mid-ear
        mid_ear = (gt[:, 3] + gt[:, 4]) / 2.0
        ref_length = np.linalg.norm(gt[:, 0] - mid_ear, axis=-1)
    else:
        ref_length = np.ones(N)

    ref_length = np.maximum(ref_length, 1e-6)  # Avoid division by zero

    # Distance per keypoint
    distances = np.linalg.norm(pred - gt, axis=-1)  # (N, 17)

    # Normalised distance
    norm_dist = distances / ref_length[:, np.newaxis]  # (N, 17)

    # Correct if within threshold
    correct = (norm_dist <= threshold).astype(float)

    # Per-joint PCK
    pck_per_joint = {}
    joint_names = [
        "nose", "l_eye", "r_eye", "l_ear", "r_ear",
        "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
        "l_wrist", "r_wrist", "l_hip", "r_hip",
        "l_knee", "r_knee", "l_ankle", "r_ankle",
    ]
    for j in range(17):
        pck_per_joint[joint_names[j]] = float(correct[:, j].mean())

    return {
        "pck_overall": float(correct.mean()),
        "pck_per_joint": pck_per_joint,
    }


def compute_mpjpe(
    pred_keypoints: np.ndarray,
    gt_keypoints: np.ndarray,
) -> Dict[str, float]:
    """
    Compute Mean Per Joint Position Error (MPJPE).

    Standard metric for 3D pose estimation (mm), also applicable
    to 2D (pixels).

    Parameters
    ----------
    pred_keypoints : (N, 17, D) predicted.
    gt_keypoints : (N, 17, D) ground truth.

    Returns
    -------
    dict
        'mpjpe': float (mean), 'mpjpe_per_joint': dict
    """
    dist = np.linalg.norm(pred_keypoints - gt_keypoints, axis=-1)  # (N, 17)

    joint_names = [
        "nose", "l_eye", "r_eye", "l_ear", "r_ear",
        "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
        "l_wrist", "r_wrist", "l_hip", "r_hip",
        "l_knee", "r_knee", "l_ankle", "r_ankle",
    ]

    per_joint = {}
    for j in range(17):
        per_joint[joint_names[j]] = float(dist[:, j].mean())

    return {
        "mpjpe": float(dist.mean()),
        "mpjpe_per_joint": per_joint,
    }


def compute_angle_error(
    pred_angles: np.ndarray,
    gt_angles: np.ndarray,
) -> Dict[str, float]:
    """
    Compute mean absolute angle error.

    Parameters
    ----------
    pred_angles : (N, K) predicted angles in degrees.
    gt_angles : (N, K) ground truth angles.

    Returns
    -------
    dict
        'mae_degrees': float, 'per_angle_error': array
    """
    errors = np.abs(pred_angles - gt_angles)
    # Handle wraparound for angles
    errors = np.minimum(errors, 360 - errors)

    return {
        "mae_degrees": float(np.nanmean(errors)),
        "per_angle_error": np.nanmean(errors, axis=0),
    }


# ── Classification Metrics ──────────────────────────────────────────

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> Dict:
    """
    Compute classification metrics for exercise recognition.

    Returns
    -------
    dict
        accuracy, f1_macro, f1_weighted, roc_auc (if probs available),
        confusion_matrix, classification_report.
    """
    if not _HAS_SKLEARN:
        logger.warning("scikit-learn not available; returning basic accuracy only.")
        correct = (y_true == y_pred).sum()
        return {"accuracy": float(correct / len(y_true))}

    results: Dict = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    if class_names:
        results["classification_report"] = classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0
        )

    # ROC-AUC (requires probability scores)
    if y_probs is not None:
        try:
            if y_probs.ndim == 2 and y_probs.shape[1] > 2:
                results["roc_auc"] = float(
                    roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
                )
            elif y_probs.ndim == 1 or y_probs.shape[1] == 2:
                probs_1d = y_probs[:, 1] if y_probs.ndim == 2 else y_probs
                results["roc_auc"] = float(roc_auc_score(y_true, probs_1d))
        except Exception as e:
            logger.warning("ROC-AUC computation failed: %s", e)

    return results


# ── System Performance Metrics ──────────────────────────────────────

def benchmark_latency(
    pipeline,
    frames: List[np.ndarray],
    warmup: int = 10,
    num_runs: int = 100,
) -> Dict[str, float]:
    """
    Benchmark end-to-end pipeline latency.

    Parameters
    ----------
    pipeline : PoseGuardPipeline
        The pipeline to benchmark.
    frames : list of np.ndarray
        Test frames.
    warmup : int
        Number of warmup iterations.
    num_runs : int
        Number of timed iterations.

    Returns
    -------
    dict
        mean_ms, std_ms, min_ms, max_ms, fps.
    """
    # Warmup
    for i in range(min(warmup, len(frames))):
        pipeline.process_frame(frames[i % len(frames)], visualize=False)

    # Timed runs
    latencies: List[float] = []
    for i in range(num_runs):
        frame = frames[i % len(frames)]
        t0 = time.perf_counter()
        pipeline.process_frame(frame, visualize=False)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)

    lat = np.array(latencies)
    return {
        "mean_ms": float(lat.mean()),
        "std_ms": float(lat.std()),
        "min_ms": float(lat.min()),
        "max_ms": float(lat.max()),
        "median_ms": float(np.median(lat)),
        "p95_ms": float(np.percentile(lat, 95)),
        "fps": float(1000.0 / lat.mean()),
    }


def get_gpu_memory_usage() -> Dict[str, float]:
    """
    Get current GPU memory usage.

    Returns
    -------
    dict
        allocated_mb, reserved_mb, max_allocated_mb.
    """
    try:
        import torch
        if torch.cuda.is_available():
            return {
                "allocated_mb": torch.cuda.memory_allocated() / 1e6,
                "reserved_mb": torch.cuda.memory_reserved() / 1e6,
                "max_allocated_mb": torch.cuda.max_memory_allocated() / 1e6,
            }
    except ImportError:
        pass
    return {"allocated_mb": 0, "reserved_mb": 0, "max_allocated_mb": 0}
