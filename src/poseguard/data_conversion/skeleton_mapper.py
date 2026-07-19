"""
poseguard.data_conversion.skeleton_mapper
=========================================
Canonical skeleton definitions and cross-dataset joint mapping.

This module defines the COCO-17 canonical skeleton used throughout
PoseGuard, plus mapping tables from Human3.6M-32, Fit3D-GHUM, and
MPI-INF-3DHP to COCO-17.

Design Philosophy
-----------------
All downstream modules (biomechanics, GA-PQNet, feedback) operate on
a single canonical skeleton.  Conversion happens once at data-loading
time, never at inference time.

References
----------
- COCO keypoint format: https://cocodataset.org/#keypoints-eval
- Human3.6M: Ionescu et al., TPAMI 2014
- Fit3D / GHUM: Fieraru et al., CVPR 2021
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ── COCO-17 Canonical Skeleton ──────────────────────────────────────

COCO_KEYPOINT_NAMES: List[str] = [
    "nose",            # 0
    "left_eye",        # 1
    "right_eye",       # 2
    "left_ear",        # 3
    "right_ear",       # 4
    "left_shoulder",   # 5
    "right_shoulder",  # 6
    "left_elbow",      # 7
    "right_elbow",     # 8
    "left_wrist",      # 9
    "right_wrist",     # 10
    "left_hip",        # 11
    "right_hip",       # 12
    "left_knee",       # 13
    "right_knee",      # 14
    "left_ankle",      # 15
    "right_ankle",     # 16
]

COCO_SKELETON_EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),      # Head
    (5, 6),                                 # Shoulders
    (5, 7), (7, 9),                         # Left arm
    (6, 8), (8, 10),                        # Right arm
    (5, 11), (6, 12),                       # Torso
    (11, 12),                               # Hips
    (11, 13), (13, 15),                     # Left leg
    (12, 14), (14, 16),                     # Right leg
]

# Keypoint index helpers
COCO_KP: Dict[str, int] = {name: idx for idx, name in enumerate(COCO_KEYPOINT_NAMES)}

# Bilateral pairs (left_idx, right_idx) for symmetry analysis
COCO_BILATERAL_PAIRS: List[Tuple[int, int]] = [
    (1, 2),    # eyes
    (3, 4),    # ears
    (5, 6),    # shoulders
    (7, 8),    # elbows
    (9, 10),   # wrists
    (11, 12),  # hips
    (13, 14),  # knees
    (15, 16),  # ankles
]


# ── Human3.6M-32 → COCO-17 Mapping ─────────────────────────────────

H36M_KEYPOINT_NAMES_32: List[str] = [
    "hip_center",       # 0
    "right_hip",        # 1
    "right_knee",       # 2
    "right_ankle",      # 3
    "right_toe",        # 4
    "right_toe_tip",    # 5
    "left_hip",         # 6
    "left_knee",        # 7
    "left_ankle",       # 8
    "left_toe",         # 9
    "left_toe_tip",     # 10
    "spine",            # 11
    "spine1",           # 12
    "neck",             # 13
    "head",             # 14
    "head_top",         # 15
    "left_shoulder_h36m",   # 16 (actually left clavicle)
    "left_shoulder",    # 17
    "left_elbow",       # 18
    "left_wrist",       # 19
    "left_wrist_end",   # 20
    "left_thumb",       # 21
    "right_shoulder_h36m",  # 22 (right clavicle)
    "right_shoulder",   # 23
    "right_elbow",      # 24
    "right_wrist",      # 25
    "right_wrist_end",  # 26
    "right_thumb",      # 27
    "left_hand",        # 28  (extra in some versions)
    "right_hand",       # 29
    "left_foot",        # 30
    "right_foot",       # 31
]

# Maps H36M-32 index → COCO-17 index.  None means "not available".
H36M_32_TO_COCO_17: Dict[int, Optional[int]] = {
    14: 0,   # head → nose (approximation)
    # eyes/ears not available in H36M
    17: 5,   # left_shoulder → left_shoulder
    23: 6,   # right_shoulder → right_shoulder
    18: 7,   # left_elbow → left_elbow
    24: 8,   # right_elbow → right_elbow
    19: 9,   # left_wrist → left_wrist
    25: 10,  # right_wrist → right_wrist
    6: 11,   # left_hip → left_hip
    1: 12,   # right_hip → right_hip
    7: 13,   # left_knee → left_knee
    2: 14,   # right_knee → right_knee
    8: 15,   # left_ankle → left_ankle
    3: 16,   # right_ankle → right_ankle
}

# The standard 17-joint subset often used in H36M papers
H36M_17_JOINT_INDICES: List[int] = [
    0, 1, 2, 3, 6, 7, 8, 11, 12, 13, 14, 17, 18, 19, 23, 24, 25
]


# ── Fit3D (GHUM) → COCO-17 Mapping ─────────────────────────────────

# Fit3D uses the GHUM parametric model with 63 joints.
# We map the most relevant joints to COCO-17.
# Indices below refer to the standard GHUM joint ordering.

FIT3D_GHUM_TO_COCO_17: Dict[int, int] = {
    15: 0,   # head → nose (approximation)
    # eyes/ears: not directly available; can interpolate
    16: 5,   # left_shoulder
    17: 6,   # right_shoulder
    18: 7,   # left_elbow
    19: 8,   # right_elbow
    20: 9,   # left_wrist
    21: 10,  # right_wrist
    1: 11,   # left_hip
    2: 12,   # right_hip
    4: 13,   # left_knee
    5: 14,   # right_knee
    7: 15,   # left_ankle
    8: 16,   # right_ankle
}


# ── MPI-INF-3DHP → COCO-17 Mapping ─────────────────────────────────

MPI_3DHP_KEYPOINT_NAMES: List[str] = [
    "spine3",           # 0
    "spine4_neck",      # 1
    "head_top",         # 2
    "right_shoulder",   # 3 (note: some versions have 'spine' at 3)
    "right_elbow",      # 4
    "right_wrist",      # 5
    "left_shoulder",    # 6
    "left_elbow",       # 7
    "left_wrist",       # 8
    "right_hip",        # 9
    "right_knee",       # 10
    "right_ankle",      # 11
    "left_hip",         # 12
    "left_knee",        # 13
    "left_ankle",       # 14
    # Additional joints (some versions have 17 or 28)
    "pelvis",           # 15 (center hip)
    "spine",            # 16
]

MPI_3DHP_TO_COCO_17: Dict[int, int] = {
    2: 0,    # head_top → nose (approximation)
    6: 5,    # left_shoulder
    3: 6,    # right_shoulder
    7: 7,    # left_elbow
    4: 8,    # right_elbow
    8: 9,    # left_wrist
    5: 10,   # right_wrist
    12: 11,  # left_hip
    9: 12,   # right_hip
    13: 13,  # left_knee
    10: 14,  # right_knee
    14: 15,  # left_ankle
    11: 16,  # right_ankle
}


# ── Mapping Functions ───────────────────────────────────────────────

def convert_keypoints_to_coco17(
    keypoints: np.ndarray,
    source_format: str,
    fill_missing: str = "zero",
) -> np.ndarray:
    """
    Convert keypoints from any supported format to COCO-17.

    Parameters
    ----------
    keypoints : np.ndarray
        Source keypoints, shape (N, D) where N is the number of
        source joints and D is 2 (x, y) or 3 (x, y, z) or
        (x, y, conf).
    source_format : str
        One of 'h36m_32', 'h36m_17', 'fit3d_ghum', 'mpi_3dhp',
        'coco_17' (identity).
    fill_missing : str
        How to handle joints not present in the source:
          'zero'        — fill with zeros.
          'interpolate' — interpolate from neighbours (best-effort).

    Returns
    -------
    np.ndarray
        Shape (17, D) COCO-17 keypoints.
    """
    D = keypoints.shape[-1]
    coco_kps = np.zeros((17, D), dtype=keypoints.dtype)

    if source_format == "coco_17":
        assert keypoints.shape[0] >= 17
        return keypoints[:17].copy()

    # Select mapping table
    mapping: Dict[int, int]
    if source_format == "h36m_32":
        mapping = H36M_32_TO_COCO_17
    elif source_format == "h36m_17":
        # H36M-17 uses a subset; build direct mapping
        mapping = _build_h36m17_mapping()
    elif source_format == "fit3d_ghum":
        mapping = FIT3D_GHUM_TO_COCO_17
    elif source_format == "mpi_3dhp":
        mapping = MPI_3DHP_TO_COCO_17
    else:
        raise ValueError(f"Unsupported source format: {source_format}")

    # Apply mapping
    for src_idx, coco_idx in mapping.items():
        if coco_idx is not None and src_idx < keypoints.shape[0]:
            coco_kps[coco_idx] = keypoints[src_idx]

    # Handle missing joints
    if fill_missing == "interpolate":
        coco_kps = _interpolate_missing(coco_kps)

    return coco_kps


def _build_h36m17_mapping() -> Dict[int, int]:
    """
    Build mapping for the common 17-joint H36M subset.

    The 17 joints are indexed 0-16 in the reduced representation:
      0: hip_center, 1: right_hip, 2: right_knee, 3: right_ankle,
      4: left_hip, 5: left_knee, 6: left_ankle, 7: spine,
      8: neck, 9: head, 10: head_top, 11: left_shoulder,
      12: left_elbow, 13: left_wrist, 14: right_shoulder,
      15: right_elbow, 16: right_wrist
    """
    return {
        9: 0,    # head → nose
        11: 5,   # left_shoulder
        14: 6,   # right_shoulder
        12: 7,   # left_elbow
        15: 8,   # right_elbow
        13: 9,   # left_wrist
        16: 10,  # right_wrist
        4: 11,   # left_hip
        1: 12,   # right_hip
        5: 13,   # left_knee
        2: 14,   # right_knee
        6: 15,   # left_ankle
        3: 16,   # right_ankle
    }


def _interpolate_missing(kps: np.ndarray) -> np.ndarray:
    """
    Best-effort interpolation for missing COCO-17 joints.

    - Eyes (1, 2): midpoint between nose (0) and ears (3, 4),
      or clone from nose if ears also missing.
    - Ears (3, 4): offset from eyes if available.
    """
    result = kps.copy()
    zero = np.zeros(kps.shape[-1])

    # If eyes are missing but nose is present, approximate
    if np.allclose(result[1], zero) and not np.allclose(result[0], zero):
        result[1] = result[0].copy()  # left_eye ≈ nose
    if np.allclose(result[2], zero) and not np.allclose(result[0], zero):
        result[2] = result[0].copy()  # right_eye ≈ nose

    # If ears are missing but eyes/nose present, approximate
    if np.allclose(result[3], zero) and not np.allclose(result[1], zero):
        result[3] = result[1].copy()  # left_ear ≈ left_eye
    if np.allclose(result[4], zero) and not np.allclose(result[2], zero):
        result[4] = result[2].copy()  # right_ear ≈ right_eye

    return result


def normalize_keypoints(
    keypoints: np.ndarray,
    img_width: int,
    img_height: int,
    mode: str = "image",
) -> np.ndarray:
    """
    Normalise keypoint coordinates.

    Parameters
    ----------
    keypoints : np.ndarray
        Shape (17, 2+) — pixel coordinates.
    img_width, img_height : int
        Image dimensions.
    mode : str
        'image' — normalise to [0, 1] by image dimensions.
        'bbox'  — normalise relative to bounding box (requires bbox).
        'torso' — normalise by torso length (robust to scale).

    Returns
    -------
    np.ndarray
        Normalised keypoints (same shape).
    """
    result = keypoints.copy().astype(np.float32)

    if mode == "image":
        result[:, 0] /= max(img_width, 1)
        result[:, 1] /= max(img_height, 1)

    elif mode == "torso":
        # Torso = distance from mid-hip to mid-shoulder
        mid_hip = (result[11, :2] + result[12, :2]) / 2.0
        mid_shoulder = (result[5, :2] + result[6, :2]) / 2.0
        torso_len = np.linalg.norm(mid_shoulder - mid_hip)
        if torso_len > 1e-6:
            result[:, :2] = (result[:, :2] - mid_hip) / torso_len

    return result


def get_adjacency_matrix(
    skeleton_edges: Optional[List[Tuple[int, int]]] = None,
    num_keypoints: int = 17,
    self_loops: bool = True,
) -> np.ndarray:
    """
    Build an adjacency matrix for the skeleton graph.

    Parameters
    ----------
    skeleton_edges : list of (int, int) or None
        If None, uses COCO_SKELETON_EDGES.
    num_keypoints : int
        Number of nodes.
    self_loops : bool
        Whether to add self-loops (identity diagonal).

    Returns
    -------
    np.ndarray
        Shape (num_keypoints, num_keypoints), binary adjacency.
    """
    if skeleton_edges is None:
        skeleton_edges = COCO_SKELETON_EDGES

    A = np.zeros((num_keypoints, num_keypoints), dtype=np.float32)
    for i, j in skeleton_edges:
        A[i, j] = 1.0
        A[j, i] = 1.0

    if self_loops:
        A += np.eye(num_keypoints, dtype=np.float32)

    return A
