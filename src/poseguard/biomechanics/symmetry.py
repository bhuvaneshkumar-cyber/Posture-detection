"""
poseguard.biomechanics.symmetry
===============================
Bilateral limb symmetry and alignment analysis.

Symmetry is a key biomechanical indicator:
  - Healthy posture exhibits high bilateral symmetry.
  - Asymmetric limb lengths suggest compensatory patterns or injury.
  - Trunk lean or hip tilt indicate postural misalignment.

Mathematical Definitions
------------------------
Limb symmetry index (LSI):
    S = 1 − |L_left − L_right| / max(L_left, L_right)

Hip alignment angle:
    α_hip = arctan2(y_R.hip − y_L.hip, |x_R.hip − x_L.hip|)

Shoulder alignment angle:
    α_shoulder = arctan2(y_R.shoulder − y_L.shoulder, |x_R.shoulder − x_L.shoulder|)

References
----------
- Knapik et al., "Preseason strength and flexibility imbalances
  associated with athletic injuries," Am J Sports Med, 1991.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .bones import BILATERAL_BONE_PAIRS, compute_bone_lengths


def compute_limb_symmetry(
    keypoints: np.ndarray,
    conf_threshold: float = 0.3,
) -> Dict[str, float]:
    """
    Compute bilateral limb symmetry indices.

    Parameters
    ----------
    keypoints : np.ndarray
        Shape (17, 2+) COCO-17 keypoints.

    Returns
    -------
    dict
        Maps pair name → symmetry index ∈ [0, 1].
        1.0 = perfect symmetry.  NaN if either limb is missing.
    """
    bone_lengths = compute_bone_lengths(keypoints, conf_threshold)
    symmetry: Dict[str, float] = {}

    for left_name, right_name in BILATERAL_BONE_PAIRS:
        l_len = bone_lengths.get(left_name, float("nan"))
        r_len = bone_lengths.get(right_name, float("nan"))

        if np.isnan(l_len) or np.isnan(r_len):
            symmetry[f"{left_name}_vs_{right_name}"] = float("nan")
        elif max(l_len, r_len) < 1e-8:
            symmetry[f"{left_name}_vs_{right_name}"] = 1.0  # Both zero-length
        else:
            symmetry[f"{left_name}_vs_{right_name}"] = (
                1.0 - abs(l_len - r_len) / max(l_len, r_len)
            )

    return symmetry


def compute_symmetry_vector(
    keypoints: np.ndarray,
    conf_threshold: float = 0.3,
) -> np.ndarray:
    """
    Compute symmetry feature vector.

    Returns
    -------
    np.ndarray
        Shape (5,) — one symmetry index per bilateral pair:
        [upper_arm, forearm, torso, thigh, shin].
    """
    sym = compute_limb_symmetry(keypoints, conf_threshold)
    pair_keys = [f"{l}_vs_{r}" for l, r in BILATERAL_BONE_PAIRS]
    return np.array(
        [sym.get(k, float("nan")) for k in pair_keys],
        dtype=np.float32,
    )


def compute_hip_alignment(
    keypoints: np.ndarray,
    conf_threshold: float = 0.3,
) -> float:
    """
    Compute hip alignment angle (tilt from horizontal).

    Returns
    -------
    float
        Angle in degrees.  0° = perfectly level.
        Positive = right hip higher.  NaN if missing.
    """
    conf = keypoints[:, 2] if keypoints.shape[1] > 2 else np.ones(17)
    if conf[11] < conf_threshold or conf[12] < conf_threshold:
        return float("nan")

    l_hip = keypoints[11, :2]
    r_hip = keypoints[12, :2]

    # |dx|: left/right order in the image flips with the camera side, and a
    # person facing the camera must not read as tilted by 180 degrees.
    dx = abs(r_hip[0] - l_hip[0])
    # In image coords, y increases downwards. When right hip is physically higher
    # (smaller y), dy = l_hip[1] - r_hip[1] > 0, producing a positive tilt angle.
    dy = l_hip[1] - r_hip[1]

    return float(np.degrees(np.arctan2(dy, dx)))


def compute_shoulder_alignment(
    keypoints: np.ndarray,
    conf_threshold: float = 0.3,
) -> float:
    """
    Compute shoulder alignment angle (tilt from horizontal).

    Returns
    -------
    float
        Angle in degrees.  0° = perfectly level.
        Positive = right shoulder higher.  NaN if missing.
    """
    conf = keypoints[:, 2] if keypoints.shape[1] > 2 else np.ones(17)
    if conf[5] < conf_threshold or conf[6] < conf_threshold:
        return float("nan")

    l_shoulder = keypoints[5, :2]
    r_shoulder = keypoints[6, :2]

    dx = abs(r_shoulder[0] - l_shoulder[0])
    # In image coords, y increases downwards. When right shoulder is physically higher
    # (smaller y), dy = l_shoulder[1] - r_shoulder[1] > 0, producing a positive tilt angle.
    dy = l_shoulder[1] - r_shoulder[1]

    return float(np.degrees(np.arctan2(dy, dx)))


def compute_knee_valgus(
    keypoints: np.ndarray,
    side: str = "left",
    conf_threshold: float = 0.3,
) -> float:
    """
    Compute knee valgus/varus angle (2D approximation).

    The valgus angle is the signed lateral deviation of the knee from
    the hip–ankle line.

    Parameters
    ----------
    side : str
        'left' or 'right'.

    Returns
    -------
    float
        Signed angle in degrees.
        Positive = valgus (knee collapses inward).
        Negative = varus (knee bows outward).
    """
    conf = keypoints[:, 2] if keypoints.shape[1] > 2 else np.ones(17)

    if side == "left":
        hip_idx, knee_idx, ankle_idx = 11, 13, 15
    else:
        hip_idx, knee_idx, ankle_idx = 12, 14, 16

    if (
        conf[hip_idx] < conf_threshold
        or conf[knee_idx] < conf_threshold
        or conf[ankle_idx] < conf_threshold
    ):
        return float("nan")

    hip = keypoints[hip_idx, :2]
    knee = keypoints[knee_idx, :2]
    ankle = keypoints[ankle_idx, :2]

    # Vectors
    hip_to_knee = knee - hip
    knee_to_ankle = ankle - knee

    # Signed angle via cross product
    cross = hip_to_knee[0] * knee_to_ankle[1] - hip_to_knee[1] * knee_to_ankle[0]
    dot = np.dot(hip_to_knee, knee_to_ankle)

    angle = float(np.degrees(np.arctan2(cross, dot)))

    # For the right side, negate to maintain consistent sign convention
    if side == "right":
        angle = -angle

    return angle
