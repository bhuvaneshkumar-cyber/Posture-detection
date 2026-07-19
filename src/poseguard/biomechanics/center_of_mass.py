"""
poseguard.biomechanics.center_of_mass
=====================================
Centre-of-mass (CoM) approximation from 2D keypoints.

The CoM is estimated using segment mass fractions from anthropometric
tables (de Leva, 1996).  Each body segment's centre is approximated
as the midpoint of its proximal and distal joints, weighted by the
segment's mass fraction.

This is a *projection* of the 3D CoM onto the image plane — sufficient
for 2D balance and stability analysis.

References
----------
- de Leva, "Adjustments to Zatsiorsky-Seluyanov's segment inertia
  parameters," J. Biomechanics 29(9):1223-1230, 1996.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


# ── Segment mass fractions (de Leva 1996, male) ────────────────────
# Each segment is defined by (proximal_kp, distal_kp, mass_fraction)
# using COCO-17 indices.

SEGMENT_DEFINITIONS_MALE = [
    # (proximal, distal, mass_fraction, name)
    # Head: approximated as nose (0) with weight
    (0, 0, 0.0694, "head"),
    # Trunk: mid-shoulder → mid-hip
    # We split into left and right torso for better approximation
    (5, 11, 0.2173, "l_trunk"),
    (6, 12, 0.2173, "r_trunk"),
    # Left upper arm
    (5, 7, 0.0271, "l_upper_arm"),
    # Left forearm + hand
    (7, 9, 0.0223, "l_forearm_hand"),
    # Right upper arm
    (6, 8, 0.0271, "r_upper_arm"),
    # Right forearm + hand
    (8, 10, 0.0223, "r_forearm_hand"),
    # Left thigh
    (11, 13, 0.1416, "l_thigh"),
    # Left shank + foot
    (13, 15, 0.0570, "l_shank_foot"),
    # Right thigh
    (12, 14, 0.1416, "r_thigh"),
    # Right shank + foot
    (14, 16, 0.0570, "r_shank_foot"),
]

SEGMENT_DEFINITIONS_FEMALE = [
    (0, 0, 0.0668, "head"),
    (5, 11, 0.2129, "l_trunk"),
    (6, 12, 0.2129, "r_trunk"),
    (5, 7, 0.0255, "l_upper_arm"),
    (7, 9, 0.0194, "l_forearm_hand"),
    (6, 8, 0.0255, "r_upper_arm"),
    (8, 10, 0.0194, "r_forearm_hand"),
    (11, 13, 0.1478, "l_thigh"),
    (13, 15, 0.0610, "l_shank_foot"),
    (12, 14, 0.1478, "r_thigh"),
    (14, 16, 0.0610, "r_shank_foot"),
]


def compute_center_of_mass(
    keypoints: np.ndarray,
    sex: str = "male",
    conf_threshold: float = 0.3,
) -> Tuple[float, float]:
    """
    Compute the approximate 2D centre of mass.

    Parameters
    ----------
    keypoints : np.ndarray
        Shape (17, 2+) COCO-17 keypoints.
    sex : str
        'male' or 'female' — selects anthropometric table.
    conf_threshold : float
        Minimum confidence for a keypoint to be used.

    Returns
    -------
    (com_x, com_y) : tuple of float
        Centre of mass coordinates in pixel space.
    """
    segments = (
        SEGMENT_DEFINITIONS_MALE if sex == "male" else SEGMENT_DEFINITIONS_FEMALE
    )
    kps = keypoints[:, :2]
    conf = keypoints[:, 2] if keypoints.shape[1] > 2 else np.ones(17)

    com = np.zeros(2, dtype=np.float64)
    total_weight = 0.0

    for prox, dist, mass_frac, name in segments:
        # Check confidence
        if conf[prox] < conf_threshold:
            continue
        if prox != dist and conf[dist] < conf_threshold:
            continue

        # Segment centre = midpoint of proximal and distal joints
        if prox == dist:
            segment_center = kps[prox].astype(np.float64)
        else:
            segment_center = (kps[prox].astype(np.float64) + kps[dist].astype(np.float64)) / 2.0

        com += mass_frac * segment_center
        total_weight += mass_frac

    if total_weight > 1e-8:
        com /= total_weight

    return (float(com[0]), float(com[1]))


def compute_com_stability(
    keypoints: np.ndarray,
    com: Tuple[float, float],
) -> float:
    """
    Compute a stability metric based on CoM position relative to
    the base of support (BoS).

    For standing poses, the BoS is approximated as the area between
    the two ankles.  The stability metric is:

        stability = 1 − |com_x − bos_center_x| / (bos_width / 2)

    clamped to [0, 1].

    Returns
    -------
    float
        Stability score ∈ [0, 1].  1.0 = CoM directly over BoS centre.
    """
    l_ankle = keypoints[15, :2]
    r_ankle = keypoints[16, :2]

    bos_center_x = (l_ankle[0] + r_ankle[0]) / 2.0
    bos_width = abs(r_ankle[0] - l_ankle[0])

    if bos_width < 1e-8:
        return 0.5  # Feet together — neutral stability

    deviation = abs(com[0] - bos_center_x) / (bos_width / 2.0)
    stability = max(0.0, 1.0 - deviation)

    return stability
