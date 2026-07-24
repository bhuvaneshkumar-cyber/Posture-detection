"""
poseguard.biomechanics.feature_extractor
========================================
Unified biomechanical feature extractor.

Aggregates all biomechanical sub-modules into a single 57-dimensional
feature vector per frame, suitable for input to GA-PQNet.

Feature Vector Layout (57 dims)
-------------------------------
  [0:10]   — 10 joint angles (degrees)
  [10:26]  — 16 bone lengths (pixels)
  [26:31]  — 5 limb symmetry scores [0, 1]
  [31:33]  — 2 alignment angles (hip, shoulder) (degrees)
  [33]     — 1 neck inclination (degrees)
  [34]     — 1 spinal inclination (degrees)
  [35:37]  — 2 knee valgus angles (L, R) (degrees)
  [37:39]  — 2 CoM coordinates (x, y) (normalised)
  [39]     — 1 temporal consistency [0, 1]
  [40:57]  — 17 joint confidences [0, 1]
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .angles import compute_angle_vector
from .bones import compute_bone_length_vector, compute_torso_length
from .symmetry import (
    compute_symmetry_vector,
    compute_hip_alignment,
    compute_shoulder_alignment,
    compute_knee_valgus,
)
from .center_of_mass import compute_center_of_mass


class BiomechanicalFeatureExtractor:
    """
    Extracts the full 57-dimensional biomechanical feature vector.

    Parameters
    ----------
    conf_threshold : float
        Minimum keypoint confidence for feature computation.
    normalise_by_torso : bool
        If True, normalise bone lengths by torso length.
    sex : str
        Sex for CoM computation ('male' or 'female').
    """

    FEATURE_DIM = 57  # 10 + 16 + 5 + 2 + 1 + 1 + 2 + 2 + 1 + 17

    def __init__(
        self,
        conf_threshold: float = 0.3,
        normalise_by_torso: bool = True,
        sex: str = "male",
    ) -> None:
        self.conf_threshold = conf_threshold
        self.normalise_by_torso = normalise_by_torso
        self.sex = sex
        self._prev_keypoints: Optional[np.ndarray] = None

    def extract(
        self,
        keypoints: np.ndarray,
        img_width: int = 1,
        img_height: int = 1,
    ) -> np.ndarray:
        """
        Extract the full biomechanical feature vector.

        Parameters
        ----------
        keypoints : np.ndarray
            Shape (17, 3) — [x, y, confidence].
        img_width, img_height : int
            Kept for compatibility with existing callers; the CoM feature is
            normalised by torso length instead of image dimensions.

        Returns
        -------
        np.ndarray
            Shape (57,) — the biomechanical feature vector.
        """
        ct = self.conf_threshold

        # 1. Joint angles (10 dims)
        angles = compute_angle_vector(keypoints, ct)

        # 2. Bone lengths (16 dims)
        bone_lengths = compute_bone_length_vector(keypoints, ct)
        if self.normalise_by_torso:
            torso = compute_torso_length(keypoints)
            if torso > 1e-6:
                bone_lengths = bone_lengths / torso

        # 3. Limb symmetry (5 dims)
        symmetry = compute_symmetry_vector(keypoints, ct)

        # 4. Alignment (2 dims)
        hip_align = compute_hip_alignment(keypoints, ct)
        shoulder_align = compute_shoulder_alignment(keypoints, ct)
        alignment = np.array([hip_align, shoulder_align], dtype=np.float32)

        # 5. Neck inclination (already in angles[8])
        neck_incl = np.array([angles[8]], dtype=np.float32)

        # 6. Spinal inclination (already in angles[9])
        spine_incl = np.array([angles[9]], dtype=np.float32)

        # 7. Knee valgus (2 dims)
        knee_valgus_l = compute_knee_valgus(keypoints, side="left", conf_threshold=ct)
        knee_valgus_r = compute_knee_valgus(keypoints, side="right", conf_threshold=ct)
        knee_valgus = np.array([knee_valgus_l, knee_valgus_r], dtype=np.float32)

        # 8. Centre of mass (2 dims, torso-relative)
        com_x, com_y = compute_center_of_mass(keypoints, self.sex, ct)
        torso = compute_torso_length(keypoints)
        if torso > 1e-6:
            com = np.array([com_x / torso, com_y / torso], dtype=np.float32)
        else:
            com = np.array([0.0, 0.0], dtype=np.float32)

        # 9. Temporal consistency (1 dim)
        temporal = self._compute_temporal_consistency(keypoints)

        # 10. Joint confidences (17 dims)
        confidences = keypoints[:, 2].astype(np.float32)

        # Concatenate
        feature = np.concatenate([
            angles,      # 10
            bone_lengths, # 16
            symmetry,    # 5
            alignment,   # 2
            neck_incl,   # 1
            spine_incl,  # 1
            knee_valgus, # 2
            com,         # 2
            temporal,    # 1
            confidences, # 17
        ])

        # Replace NaN with 0 for downstream processing
        feature = np.nan_to_num(feature, nan=0.0)

        # Update state for next frame
        self._prev_keypoints = keypoints.copy()

        return feature

    def _compute_temporal_consistency(self, keypoints: np.ndarray) -> np.ndarray:
        """
        Compute temporal consistency metric.

        C(t) = 1 − (1/N) * Σ ||k_i(t) − k_i(t−1)||

        Normalised by torso length to be scale-invariant.

        Returns
        -------
        np.ndarray
            Shape (1,) — consistency ∈ [0, 1].
        """
        if self._prev_keypoints is None:
            return np.array([1.0], dtype=np.float32)

        # Only use joints with sufficient confidence in both frames
        curr = keypoints[:, :2]
        prev = self._prev_keypoints[:, :2]
        conf_curr = keypoints[:, 2]
        conf_prev = self._prev_keypoints[:, 2]

        mask = (conf_curr >= self.conf_threshold) & (conf_prev >= self.conf_threshold)

        if mask.sum() == 0:
            return np.array([1.0], dtype=np.float32)

        # Per-joint displacement
        displacements = np.linalg.norm(curr[mask] - prev[mask], axis=1)

        # Normalise by torso length
        torso = compute_torso_length(keypoints)
        if torso > 1e-6:
            displacements = displacements / torso

        # Mean displacement → consistency score
        mean_disp = displacements.mean()
        consistency = max(0.0, 1.0 - mean_disp)

        return np.array([consistency], dtype=np.float32)

    def reset(self) -> None:
        """Reset temporal state (e.g. on scene change)."""
        self._prev_keypoints = None

    @staticmethod
    def get_feature_names() -> list:
        """Return human-readable names for each feature dimension."""
        from .angles import ANGLE_NAMES
        from .bones import BONE_NAMES

        names = []
        names.extend([f"angle_{n}" for n in ANGLE_NAMES])
        names.extend([f"bone_len_{n}" for n in BONE_NAMES])
        names.extend([
            "sym_upper_arm", "sym_forearm", "sym_torso",
            "sym_thigh", "sym_shin",
        ])
        names.extend(["align_hip", "align_shoulder"])
        names.append("neck_inclination")
        names.append("spinal_inclination")
        names.extend(["valgus_left_knee", "valgus_right_knee"])
        names.extend(["com_x", "com_y"])
        names.append("temporal_consistency")
        names.extend([f"conf_kp{i}" for i in range(17)])
        return names
