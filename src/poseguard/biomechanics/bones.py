"""
poseguard.biomechanics.bones
============================
Bone vector and bone length computation from COCO-17 keypoints.

Each bone is defined as a directed vector from proximal to distal joint.
Bone lengths are used for:
  - Scale normalisation (torso-relative features)
  - Limb symmetry analysis
  - Body proportion validation

References
----------
- Winter, "Biomechanics and Motor Control of Human Movement," 4th ed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class BoneDefinition:
    """A bone connecting two keypoints."""
    name: str
    proximal: int  # Proximal (closer to torso) keypoint index
    distal: int    # Distal (further from torso) keypoint index


# ── 16 Anatomical bones in COCO-17 ─────────────────────────────────

BONE_DEFINITIONS: List[BoneDefinition] = [
    # Head
    BoneDefinition("nose_leye",        0, 1),
    BoneDefinition("nose_reye",        0, 2),
    BoneDefinition("leye_lear",        1, 3),
    BoneDefinition("reye_rear",        2, 4),
    # Upper body
    BoneDefinition("shoulder_span",    5, 6),
    BoneDefinition("l_upper_arm",      5, 7),
    BoneDefinition("l_forearm",        7, 9),
    BoneDefinition("r_upper_arm",      6, 8),
    BoneDefinition("r_forearm",        8, 10),
    # Torso
    BoneDefinition("l_torso",          5, 11),
    BoneDefinition("r_torso",          6, 12),
    BoneDefinition("hip_span",         11, 12),
    # Lower body
    BoneDefinition("l_thigh",          11, 13),
    BoneDefinition("l_shin",           13, 15),
    BoneDefinition("r_thigh",          12, 14),
    BoneDefinition("r_shin",           14, 16),
]

BONE_NAMES: List[str] = [b.name for b in BONE_DEFINITIONS]

# Bilateral bone pairs for symmetry analysis
BILATERAL_BONE_PAIRS: List[Tuple[str, str]] = [
    ("l_upper_arm", "r_upper_arm"),
    ("l_forearm", "r_forearm"),
    ("l_torso", "r_torso"),
    ("l_thigh", "r_thigh"),
    ("l_shin", "r_shin"),
]


def compute_bone_vectors(
    keypoints: np.ndarray,
    conf_threshold: float = 0.3,
) -> Dict[str, np.ndarray]:
    """
    Compute all bone vectors.

    Parameters
    ----------
    keypoints : np.ndarray
        Shape (17, 2+).

    Returns
    -------
    dict
        Maps bone name → vector (distal − proximal), shape (2,) or (3,).
        Missing bones (low confidence) have NaN values.
    """
    kps = keypoints[:, :2]
    conf = keypoints[:, 2] if keypoints.shape[1] > 2 else np.ones(17)

    vectors: Dict[str, np.ndarray] = {}
    for bone in BONE_DEFINITIONS:
        if conf[bone.proximal] >= conf_threshold and conf[bone.distal] >= conf_threshold:
            vectors[bone.name] = kps[bone.distal] - kps[bone.proximal]
        else:
            vectors[bone.name] = np.full(2, np.nan, dtype=np.float32)

    return vectors


def compute_bone_lengths(
    keypoints: np.ndarray,
    conf_threshold: float = 0.3,
) -> Dict[str, float]:
    """
    Compute the Euclidean length of every bone.

    Returns
    -------
    dict
        Maps bone name → length in pixels.  NaN for missing bones.
    """
    vectors = compute_bone_vectors(keypoints, conf_threshold)
    return {
        name: float(np.linalg.norm(vec)) if not np.any(np.isnan(vec)) else float("nan")
        for name, vec in vectors.items()
    }


def compute_bone_length_vector(
    keypoints: np.ndarray,
    conf_threshold: float = 0.3,
) -> np.ndarray:
    """
    Compute the 16-dimensional bone length feature vector.

    Returns
    -------
    np.ndarray
        Shape (16,).
    """
    lengths = compute_bone_lengths(keypoints, conf_threshold)
    return np.array([lengths.get(name, float("nan")) for name in BONE_NAMES], dtype=np.float32)


def compute_torso_length(keypoints: np.ndarray) -> float:
    """
    Compute torso length (mid-hip → mid-shoulder).

    This is the canonical scale normaliser.

    Returns
    -------
    float
        Torso length in pixels.
    """
    mid_hip = (keypoints[11, :2] + keypoints[12, :2]) / 2.0
    mid_shoulder = (keypoints[5, :2] + keypoints[6, :2]) / 2.0
    return float(np.linalg.norm(mid_shoulder - mid_hip))
