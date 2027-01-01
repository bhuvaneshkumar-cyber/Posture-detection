"""
Regression tests for failures the original suite let through.

Each of these once passed CI while the real system produced nothing usable.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

from poseguard.biomechanics.feature_extractor import BiomechanicalFeatureExtractor
from poseguard.data_conversion.skeleton_mapper import get_adjacency_matrix
from poseguard.feedback.feedback_engine import FeedbackEngine
from poseguard.models.gapqnet import GAPQNet, build_node_features
from poseguard.models.pose_estimator import RTMPoseEstimator
from poseguard.training.train_gapqnet import (
    PostureQualityDataset, split_train_val, train_gapqnet,
)
from poseguard.utils.checkpoint import ModelEMA
from poseguard.utils.config import GAPQNetConfig, TrainingConfig

from ._fixtures import make_standing_pose


class _FakeRTMPose:
    """Stands in for the ONNX session: input NCHW (1, 3, 256, 192), SimCC out."""

    class _Input:
        name = "input"
        shape = [1, 3, 256, 192]

    def get_inputs(self):
        return [self._Input()]

    def run(self, _names, feeds):
        self.blob = feeds["input"]
        # Every joint peaks at the centre of the crop, 0.8 on a wide Gaussian.
        bins_x, bins_y = np.arange(384), np.arange(512)
        x = 0.8 * np.exp(-((bins_x - 192) ** 2) / (2 * 5.66**2))
        y = 0.9 * np.exp(-((bins_y - 256) ** 2) / (2 * 5.66**2))
        return [np.tile(x, (1, 17, 1)), np.tile(y, (1, 17, 1))]


def test_rtmpose_input_layout_coordinates_and_confidence(monkeypatch):
    session = _FakeRTMPose()
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **k: session)
    estimator = RTMPoseEstimator(checkpoint_path="x.onnx", device="cpu")

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[..., 2] = 255  # pure red in BGR
    keypoints = estimator.estimate(frame, (100, 50, 300, 450))

    assert session.blob.shape == (1, 3, 256, 192)
    centre = session.blob[0, :, 128, 96]
    assert centre[0] > 0 > centre[2]  # red arrives in channel 0, i.e. RGB
    np.testing.assert_allclose(keypoints[:, :2], [[200, 250]] * 17, atol=0.01)
    np.testing.assert_allclose(keypoints[:, 2], 0.8, atol=1e-6)  # clears 0.3


def _node_features(pose):
    return build_node_features(pose, BiomechanicalFeatureExtractor().extract(pose))


def test_node_features_ignore_position_and_scale():
    pose = make_standing_pose()
    moved = pose.copy()
    moved[:, :2] = moved[:, :2] * 3.0 + 800.0

    np.testing.assert_allclose(_node_features(pose), _node_features(moved), atol=1e-4)
    assert np.abs(_node_features(pose)).max() <= 3.0


def test_large_joint_error_produces_a_correction():
    reference = make_standing_pose()
    current = reference.copy()
    current[15, :2] = current[13, :2] + [-50, 0]  # left knee bent 90 degrees

    feedback = FeedbackEngine().generate_feedback(
        current, reference, np.full(17, 1 / 17), quality_score=0.2, uncertainty=0.1,
    )
    assert [issue.joint for issue in feedback.issues] == ["left knee"]


def test_facing_the_camera_is_not_a_tilt():
    facing = make_standing_pose()
    facing[:, 0] = 200 - facing[:, 0]  # left joints now on the image right

    feedback = FeedbackEngine().generate_feedback(
        facing, facing, np.full(17, 1 / 17), quality_score=0.5, uncertainty=0.1,
    )
    assert feedback.alignment_issues == []


def test_split_holds_out_contiguous_blocks_per_clip():
    n = 200
    features = np.zeros((n, 17, 7), dtype=np.float32)
    features[:, 0, 0] = np.arange(n)
    dataset = PostureQualityDataset(
        features, np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.float32),
        get_adjacency_matrix(), groups=["a"] * 100 + ["b"] * 100,
    )
    train, val = split_train_val(dataset, val_fraction=0.2, seed=0)
    train_ids = set(train.node_features[:, 0, 0].tolist())
    val_ids = val.node_features[:, 0, 0]

    assert len(train) == 160 and not train_ids & set(val_ids.tolist())
    for group in ("a", "b"):
        ids = val_ids[[g == group for g in val.groups]]
        assert len(ids) == 20 and ids.max() - ids.min() == 19


def test_ema_tracks_a_short_run():
    layer = torch.nn.Linear(1, 1, bias=False)
    layer.weight.data.fill_(0.0)
    ema = ModelEMA(layer, decay=0.9998)
    layer.weight.data.fill_(1.0)
    for _ in range(50):
        ema.update(layer)
    assert ema.shadow["weight"].item() > 0.95


def _fault_dataset(n: int, seed: int) -> PostureQualityDataset:
    """Standing poses; 'incorrect' ones have one limb joint moved ~10%."""
    rng = np.random.default_rng(seed)
    features, labels = [], rng.integers(0, 2, n)
    for correct in labels:
        pose = make_standing_pose()
        pose[:, :2] += rng.normal(0, 1.0, (17, 2))
        if not correct:
            pose[rng.choice([9, 15]), :2] += rng.choice([-1, 1], 2) * 20
        features.append(_node_features(pose))
    return PostureQualityDataset(
        np.stack(features), np.zeros(n, dtype=np.int64),
        labels.astype(np.float32), get_adjacency_matrix(),
    )


def test_training_learns_subtle_faults_and_returns_best_model(tmp_path):
    """Without input standardisation this stays near 50%."""
    torch.manual_seed(0)
    config = TrainingConfig(
        epochs=12, batch_size=32, gradient_accumulation_steps=1,
        num_workers=0, pin_memory=False, save_interval=100,
    )
    config.optimizer.lr = 3e-3
    model = GAPQNet(hidden_dim=16, num_heads=2, num_exercises=2, exercise_embed_dim=4)
    train, val = _fault_dataset(600, 0), _fault_dataset(200, 1)
    logging.getLogger("gapqnet_train").setLevel(logging.WARNING)
    metrics = train_gapqnet(model, train, val, config, GAPQNetConfig(), str(tmp_path))
    assert metrics["val_accuracy"] > 0.9

    # The model handed back is the one that was validated.
    model.cpu().eval()
    with torch.no_grad():
        out = model(val.node_features, val.adjacency, val.exercise_ids)
    accuracy = ((out["quality_score"] >= 0.5) == (val.quality_scores >= 0.5)).float().mean()
    assert abs(float(accuracy) - metrics["val_accuracy"]) < 1e-6


def test_exercise_id_outside_the_embedding_is_rejected(tmp_path):
    dataset = _fault_dataset(4, 0)
    dataset.exercise_ids[0] = 99
    with pytest.raises(ValueError, match="num_exercises"):
        train_gapqnet(
            GAPQNet(hidden_dim=8, num_heads=1), dataset, dataset,
            TrainingConfig(), GAPQNetConfig(), str(tmp_path),
        )
