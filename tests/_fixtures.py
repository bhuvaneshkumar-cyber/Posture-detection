"""
tests._fixtures
================
Shared synthetic pose fixtures for the PoseGuard test suite.

Previously, ``_make_standing_pose`` lived in ``test_biomechanics.py`` and was
imported into ``test_pipeline.py`` via a cross-file import, which broke when
pytest collected either file in isolation. Centralising the fixture here
removes that fragility.
"""

from __future__ import annotations

import numpy as np


def make_standing_pose() -> np.ndarray:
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

    Returns
    -------
    np.ndarray
        Shape (17, 3) — [x, y, confidence] in COCO-17 order.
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
