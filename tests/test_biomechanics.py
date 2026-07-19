"""
Tests for the biomechanics module.

Validates angle computation, bone lengths, symmetry, and CoM
against known geometric configurations.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from biomechanics.angles import (
    compute_angle_3points,
    compute_signed_angle_2d,
    compute_all_joint_angles,
    compute_angle_vector,
)
from biomechanics.bones import (
    compute_bone_vectors,
    compute_bone_lengths,
    compute_torso_length,
)
from biomechanics.symmetry import (
    compute_limb_symmetry,
    compute_hip_alignment,
    compute_shoulder_alignment,
    compute_knee_valgus,
)
from biomechanics.center_of_mass import compute_center_of_mass
from biomechanics.feature_extractor import BiomechanicalFeatureExtractor


def _make_standing_pose() -> np.ndarray:
    """
    Create a synthetic 'standing' pose (T-pose) for testing.

    Joints are arranged in a symmetric T-pose:
        - Head at (100, 20)
        - Shoulders at y=50, symmetric about x=100
        - Elbows at y=50, extended
        - Wrists at y=50, extended
        - Hips at y=120, symmetric
        - Knees at y=170, straight
        - Ankles at y=220, straight
    All confidences = 1.0.
    """
    kps = np.array([
        [100, 20, 1.0],   # 0  nose
        [90, 15, 1.0],    # 1  left_eye
        [110, 15, 1.0],   # 2  right_eye
        [80, 20, 1.0],    # 3  left_ear
        [120, 20, 1.0],   # 4  right_ear
        [70, 50, 1.0],    # 5  left_shoulder
        [130, 50, 1.0],   # 6  right_shoulder
        [40, 50, 1.0],    # 7  left_elbow
        [160, 50, 1.0],   # 8  right_elbow
        [10, 50, 1.0],    # 9  left_wrist
        [190, 50, 1.0],   # 10 right_wrist
        [80, 120, 1.0],   # 11 left_hip
        [120, 120, 1.0],  # 12 right_hip
        [80, 170, 1.0],   # 13 left_knee
        [120, 170, 1.0],  # 14 right_knee
        [80, 220, 1.0],   # 15 left_ankle
        [120, 220, 1.0],  # 16 right_ankle
    ], dtype=np.float32)
    return kps


class TestAngleComputation:
    """Test suite for angle computation."""

    def test_right_angle(self):
        """90° angle at vertex."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([0.0, 1.0])
        angle = compute_angle_3points(a, b, c)
        assert abs(angle - 90.0) < 0.01

    def test_straight_angle(self):
        """180° angle (straight line)."""
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 0.0])
        c = np.array([2.0, 0.0])
        angle = compute_angle_3points(a, b, c)
        assert abs(angle - 180.0) < 0.01

    def test_45_degree_angle(self):
        """45° angle."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([1.0, 1.0])
        angle = compute_angle_3points(a, b, c)
        assert abs(angle - 45.0) < 0.01

    def test_degenerate_angle(self):
        """Coincident joints → 0°."""
        a = np.array([1.0, 1.0])
        b = np.array([1.0, 1.0])
        c = np.array([2.0, 2.0])
        angle = compute_angle_3points(a, b, c)
        assert angle == 0.0

    def test_signed_angle_positive(self):
        """Counter-clockwise → positive."""
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 0.0])
        c = np.array([0.0, 1.0])
        angle = compute_signed_angle_2d(a, b, c)
        assert angle > 0

    def test_all_joint_angles_standing(self):
        """All angles should be computed for a valid pose."""
        kps = _make_standing_pose()
        angles = compute_all_joint_angles(kps)
        assert len(angles) == 10
        # Elbow angles should be ~180° (straight arms in T-pose)
        assert abs(angles["left_elbow"] - 180.0) < 1.0
        assert abs(angles["right_elbow"] - 180.0) < 1.0

    def test_angle_vector_shape(self):
        """Angle vector should be (10,)."""
        kps = _make_standing_pose()
        vec = compute_angle_vector(kps)
        assert vec.shape == (10,)


class TestBoneComputation:
    """Test suite for bone vector/length computation."""

    def test_bone_lengths_positive(self):
        """All bone lengths should be positive."""
        kps = _make_standing_pose()
        lengths = compute_bone_lengths(kps)
        for name, length in lengths.items():
            if not np.isnan(length):
                assert length >= 0, f"{name} has negative length"

    def test_torso_length(self):
        """Torso length should be mid-hip to mid-shoulder distance."""
        kps = _make_standing_pose()
        torso = compute_torso_length(kps)
        # Mid-shoulder = (70+130)/2, 50 = (100, 50)
        # Mid-hip = (80+120)/2, 120 = (100, 120)
        expected = 70.0  # Vertical distance
        assert abs(torso - expected) < 1.0

    def test_symmetric_arms(self):
        """Left and right arms should have equal lengths in T-pose."""
        kps = _make_standing_pose()
        lengths = compute_bone_lengths(kps)
        assert abs(lengths["l_upper_arm"] - lengths["r_upper_arm"]) < 0.1
        assert abs(lengths["l_forearm"] - lengths["r_forearm"]) < 0.1


class TestSymmetry:
    """Test suite for symmetry and alignment analysis."""

    def test_perfect_symmetry(self):
        """T-pose should have near-perfect bilateral symmetry."""
        kps = _make_standing_pose()
        sym = compute_limb_symmetry(kps)
        for pair, score in sym.items():
            if not np.isnan(score):
                assert score > 0.9, f"{pair} symmetry too low: {score}"

    def test_level_hips(self):
        """T-pose should have level hips (alignment ≈ 0°)."""
        kps = _make_standing_pose()
        hip_align = compute_hip_alignment(kps)
        assert abs(hip_align) < 1.0

    def test_level_shoulders(self):
        """T-pose should have level shoulders (alignment ≈ 0°)."""
        kps = _make_standing_pose()
        shoulder_align = compute_shoulder_alignment(kps)
        assert abs(shoulder_align) < 1.0


class TestCenterOfMass:
    """Test suite for CoM computation."""

    def test_com_symmetric_pose(self):
        """CoM of T-pose should be near the body midline."""
        kps = _make_standing_pose()
        com_x, com_y = compute_center_of_mass(kps)
        assert abs(com_x - 100.0) < 10.0  # Midline at x=100


class TestFeatureExtractor:
    """Test suite for the full biomechanical feature extractor."""

    def test_feature_vector_shape(self):
        """Feature vector should be (57,)."""
        extractor = BiomechanicalFeatureExtractor()
        kps = _make_standing_pose()
        features = extractor.extract(kps, img_width=200, img_height=240)
        assert features.shape == (57,)

    def test_no_nan_values(self):
        """All features should be numeric (NaN replaced with 0)."""
        extractor = BiomechanicalFeatureExtractor()
        kps = _make_standing_pose()
        features = extractor.extract(kps, img_width=200, img_height=240)
        assert not np.any(np.isnan(features))

    def test_temporal_consistency_initial(self):
        """First frame should have temporal consistency = 1.0."""
        extractor = BiomechanicalFeatureExtractor()
        kps = _make_standing_pose()
        features = extractor.extract(kps)
        # Temporal consistency is at index 39
        assert features[39] == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
