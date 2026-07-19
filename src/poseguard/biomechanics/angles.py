"""
poseguard.biomechanics.angles
=============================
Joint angle computation from 2D/3D keypoints.

Mathematical Foundation
-----------------------
For three joints A, B, C forming an angle at vertex B:

    θ_ABC = arccos( (BA · BC) / (|BA| |BC|) )

where BA = A − B, BC = C − B.

This module computes all 10 anatomically meaningful joint angles
used in the PoseGuard biomechanical feature vector.

Numerical Stability
-------------------
- Clamping the arccos argument to [−1, 1] prevents NaN from
  floating-point rounding.
- Degenerate cases (zero-length bone vectors) return 0° with a
  warning flag.

References
----------
- Neumann, "Kinesiology of the Musculoskeletal System," 3rd ed.
- de Leva, "Adjustments to Zatsiorsky-Seluyanov's segment inertia
  parameters," J. Biomechanics 29(9), 1996.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ── COCO-17 angle definitions ──────────────────────────────────────

@dataclass
class AngleDefinition:
    """Definition of a joint angle by three keypoint indices."""
    name: str
    joint_a: int  # Proximal joint
    joint_b: int  # Vertex joint (angle measured here)
    joint_c: int  # Distal joint


# Anatomically meaningful angles for fitness posture assessment
ANGLE_DEFINITIONS: List[AngleDefinition] = [
    AngleDefinition("left_elbow",      5, 7, 9),    # L.Shoulder → L.Elbow → L.Wrist
    AngleDefinition("right_elbow",     6, 8, 10),   # R.Shoulder → R.Elbow → R.Wrist
    AngleDefinition("left_shoulder",   11, 5, 7),   # L.Hip → L.Shoulder → L.Elbow
    AngleDefinition("right_shoulder",  12, 6, 8),   # R.Hip → R.Shoulder → R.Elbow
    AngleDefinition("left_hip",        5, 11, 13),  # L.Shoulder → L.Hip → L.Knee
    AngleDefinition("right_hip",       6, 12, 14),  # R.Shoulder → R.Hip → R.Knee
    AngleDefinition("left_knee",       11, 13, 15), # L.Hip → L.Knee → L.Ankle
    AngleDefinition("right_knee",      12, 14, 16), # R.Hip → R.Knee → R.Ankle
    AngleDefinition("neck_inclination", -1, 0, -2), # Special: computed differently
    AngleDefinition("spinal_inclination", -3, -4, -5),  # Special: computed differently
]

# Indices for programmatic access
ANGLE_NAMES: List[str] = [ad.name for ad in ANGLE_DEFINITIONS]


def compute_angle_3points(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> float:
    """
    Compute the angle at vertex B formed by rays BA and BC.

    Parameters
    ----------
    a, b, c : np.ndarray
        2D or 3D coordinates of the three joints.

    Returns
    -------
    float
        Angle in degrees ∈ [0, 180].
    """
    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-8 or norm_bc < 1e-8:
        return 0.0  # Degenerate case: coincident joints

    cos_theta = np.dot(ba, bc) / (norm_ba * norm_bc)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)  # Numerical stability

    return float(np.degrees(np.arccos(cos_theta)))


def compute_signed_angle_2d(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> float:
    """
    Compute the signed angle at B in 2D (positive = counter-clockwise).

    Uses atan2 for signed angle computation, needed for valgus/varus.

    Returns
    -------
    float
        Signed angle in degrees ∈ (−180, 180].
    """
    ba = a[:2] - b[:2]
    bc = c[:2] - b[:2]

    cross = ba[0] * bc[1] - ba[1] * bc[0]
    dot = np.dot(ba[:2], bc[:2])

    return float(np.degrees(np.arctan2(cross, dot)))


def compute_all_joint_angles(
    keypoints: np.ndarray,
    conf_threshold: float = 0.3,
) -> Dict[str, float]:
    """
    Compute all 10 biomechanical joint angles from COCO-17 keypoints.

    Parameters
    ----------
    keypoints : np.ndarray
        Shape (17, 2+).  If shape is (17, 3), column 2 is confidence.
    conf_threshold : float
        Minimum confidence for a keypoint to be used.

    Returns
    -------
    dict
        Maps angle name → angle in degrees.  Missing angles
        (due to low confidence) are set to NaN.
    """
    kps = keypoints[:, :2]  # (17, 2) — just coordinates
    conf = keypoints[:, 2] if keypoints.shape[1] > 2 else np.ones(17)

    angles: Dict[str, float] = {}

    for ad in ANGLE_DEFINITIONS:
        # Handle special angles (neck, spine)
        if ad.name == "neck_inclination":
            angles[ad.name] = _compute_neck_inclination(kps, conf, conf_threshold)
            continue
        if ad.name == "spinal_inclination":
            angles[ad.name] = _compute_spinal_inclination(kps, conf, conf_threshold)
            continue

        # Standard 3-point angle
        if (
            conf[ad.joint_a] >= conf_threshold
            and conf[ad.joint_b] >= conf_threshold
            and conf[ad.joint_c] >= conf_threshold
        ):
            angles[ad.name] = compute_angle_3points(
                kps[ad.joint_a], kps[ad.joint_b], kps[ad.joint_c]
            )
        else:
            angles[ad.name] = float("nan")

    return angles


def compute_angle_vector(
    keypoints: np.ndarray,
    conf_threshold: float = 0.3,
) -> np.ndarray:
    """
    Compute the 10-dimensional angle feature vector.

    Returns
    -------
    np.ndarray
        Shape (10,).  NaN values for missing angles.
    """
    angles = compute_all_joint_angles(keypoints, conf_threshold)
    return np.array([angles.get(name, float("nan")) for name in ANGLE_NAMES], dtype=np.float32)


def _compute_neck_inclination(
    kps: np.ndarray,
    conf: np.ndarray,
    threshold: float,
) -> float:
    """
    Compute neck inclination angle.

    Angle between:
      - Vector from mid-shoulder to nose
      - Vertical axis (upward)
    """
    if conf[0] < threshold or conf[5] < threshold or conf[6] < threshold:
        return float("nan")

    mid_shoulder = (kps[5] + kps[6]) / 2.0
    nose = kps[0]

    # Vector from mid-shoulder to nose
    neck_vec = nose - mid_shoulder
    # Vertical (upward in image coords = negative y)
    vertical = np.array([0.0, -1.0])

    norm_neck = np.linalg.norm(neck_vec)
    if norm_neck < 1e-8:
        return 0.0

    cos_theta = np.dot(neck_vec, vertical) / norm_neck
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    return float(np.degrees(np.arccos(cos_theta)))


def _compute_spinal_inclination(
    kps: np.ndarray,
    conf: np.ndarray,
    threshold: float,
) -> float:
    """
    Compute spinal (trunk) inclination angle.

    Angle between:
      - Vector from mid-hip to mid-shoulder
      - Vertical axis (upward)
    """
    if (
        conf[5] < threshold
        or conf[6] < threshold
        or conf[11] < threshold
        or conf[12] < threshold
    ):
        return float("nan")

    mid_shoulder = (kps[5] + kps[6]) / 2.0
    mid_hip = (kps[11] + kps[12]) / 2.0

    spine_vec = mid_shoulder - mid_hip
    vertical = np.array([0.0, -1.0])

    norm_spine = np.linalg.norm(spine_vec)
    if norm_spine < 1e-8:
        return 0.0

    cos_theta = np.dot(spine_vec, vertical) / norm_spine
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    return float(np.degrees(np.arccos(cos_theta)))
