"""
Tests for GA-PQNet model.

Validates forward pass, loss computation, uncertainty estimation,
and node feature construction.
"""

from __future__ import annotations

import numpy as np
import torch
import pytest
from unittest.mock import patch

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from poseguard.models.gapqnet import GAPQNet, GAPQNetLoss, build_node_features
from poseguard.data_conversion.skeleton_mapper import get_adjacency_matrix


@pytest.fixture
def model():
    """Create a small GA-PQNet for testing."""
    return GAPQNet(
        num_keypoints=17,
        node_feature_dim=7,
        hidden_dim=32,
        num_heads=2,
        num_gat_layers=2,
        num_exercises=5,
        exercise_embed_dim=16,
        dropout=0.1,
        mc_dropout_samples=3,  # Small for fast tests
    )


@pytest.fixture
def adjacency():
    """COCO-17 adjacency matrix as tensor."""
    adj = get_adjacency_matrix()
    return torch.from_numpy(adj).float()


class TestGAPQNetForward:
    """Test GA-PQNet forward pass."""

    def test_output_shapes(self, model, adjacency):
        """All outputs should have correct shapes."""
        B = 4
        node_feats = torch.randn(B, 17, 7)
        exercise_ids = torch.zeros(B, dtype=torch.long)

        out = model(node_feats, adjacency, exercise_ids)

        assert out["quality_score"].shape == (B, 1)
        assert out["joint_attention"].shape == (B, 17)
        assert out["aleatoric_uncertainty"].shape == (B, 1)
        assert out["exercise_gate"].shape == (B, 17)

    def test_quality_score_range(self, model, adjacency):
        """Quality score should be in [0, 1] (sigmoid output)."""
        node_feats = torch.randn(8, 17, 7)
        exercise_ids = torch.zeros(8, dtype=torch.long)

        out = model(node_feats, adjacency, exercise_ids)
        q = out["quality_score"]

        assert (q >= 0).all() and (q <= 1).all()

    def test_attention_sums_to_one(self, model, adjacency):
        """Joint attention should sum to 1 (softmax)."""
        node_feats = torch.randn(4, 17, 7)
        exercise_ids = torch.zeros(4, dtype=torch.long)

        out = model(node_feats, adjacency, exercise_ids)
        attn = out["joint_attention"]

        sums = attn.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_uncertainty_positive(self, model, adjacency):
        """Aleatoric uncertainty should be positive (softplus)."""
        node_feats = torch.randn(4, 17, 7)
        exercise_ids = torch.zeros(4, dtype=torch.long)

        out = model(node_feats, adjacency, exercise_ids)
        assert (out["aleatoric_uncertainty"] > 0).all()

    def test_different_exercises_give_different_gates(self, model, adjacency):
        """Different exercise IDs should produce different gate patterns."""
        node_feats = torch.randn(1, 17, 7)

        out_0 = model(node_feats, adjacency, torch.tensor([0]))
        out_1 = model(node_feats, adjacency, torch.tensor([1]))

        # Exercise gates should differ
        gate_0 = out_0["exercise_gate"]
        gate_1 = out_1["exercise_gate"]
        assert not torch.allclose(gate_0, gate_1, atol=1e-3)


class TestGAPQNetUncertainty:
    """Test MC Dropout uncertainty estimation."""

    def test_uncertainty_restores_callers_mode(self, model, adjacency):
        """MC dropout should not silently change the caller's train mode."""
        node_feats = torch.randn(1, 17, 7)
        exercise_ids = torch.zeros(1, dtype=torch.long)

        model.eval()
        model.predict_with_uncertainty(node_feats, adjacency, exercise_ids)
        assert not model.training

        model.train()
        model.predict_with_uncertainty(node_feats, adjacency, exercise_ids)
        assert model.training

    def test_attention_uses_mean_logits(self, model, adjacency):
        """MC attention should be softmax(mean logits), not mean probabilities."""
        node_feats = torch.randn(1, 17, 7)
        exercise_ids = torch.zeros(1, dtype=torch.long)
        outputs = []
        for quality, logits in ((0.2, [8.0] + [-8.0] * 16), (0.8, [-8.0] + [8.0] * 16)):
            logits_tensor = torch.tensor([logits], dtype=torch.float32)
            outputs.append({
                "quality_score": torch.tensor([[quality]]),
                "joint_attention": torch.softmax(logits_tensor, dim=-1),
                "joint_attention_logits": logits_tensor,
                "exercise_gate": torch.ones(1, 17),
                "aleatoric_uncertainty": torch.ones(1, 1),
            })

        model.mc_dropout_samples = 2
        with patch.object(model, "forward", side_effect=outputs):
            result = model.predict_with_uncertainty(node_feats, adjacency, exercise_ids)

        expected = torch.softmax(torch.zeros(1, 17), dim=-1)
        assert torch.allclose(result["joint_attention"], expected, atol=1e-6)

    def test_uncertainty_output_shapes(self, model, adjacency):
        """Uncertainty prediction should return correct shapes."""
        node_feats = torch.randn(2, 17, 7)
        exercise_ids = torch.zeros(2, dtype=torch.long)

        out = model.predict_with_uncertainty(node_feats, adjacency, exercise_ids)

        assert out["quality_score"].shape == (2, 1)
        assert out["quality_std"].shape == (2, 1)
        assert out["total_uncertainty"].shape == (2, 1)

    def test_uncertainty_non_negative(self, model, adjacency):
        """All uncertainty measures should be non-negative."""
        node_feats = torch.randn(2, 17, 7)
        exercise_ids = torch.zeros(2, dtype=torch.long)

        out = model.predict_with_uncertainty(node_feats, adjacency, exercise_ids)

        assert (out["quality_std"] >= 0).all()
        assert (out["total_uncertainty"] >= 0).all()

    def test_single_mc_sample_is_finite(self, model, adjacency):
        """A one-sample uncertainty estimate should not produce NaN variance."""
        model.mc_dropout_samples = 1
        node_feats = torch.randn(1, 17, 7)
        out = model.predict_with_uncertainty(
            node_feats,
            adjacency,
            torch.zeros(1, dtype=torch.long),
        )
        assert torch.isfinite(out["quality_std"]).all()
        assert torch.isfinite(out["total_uncertainty"]).all()


class TestGAPQNetLoss:
    """Test loss computation."""

    def test_loss_computes(self, model, adjacency):
        """Loss should compute without errors."""
        criterion = GAPQNetLoss()
        node_feats = torch.randn(4, 17, 7)
        exercise_ids = torch.zeros(4, dtype=torch.long)

        predictions = model(node_feats, adjacency, exercise_ids)
        targets = {"quality_score": torch.rand(4, 1)}

        losses = criterion(predictions, targets)
        assert "total_loss" in losses
        assert losses["total_loss"].requires_grad

    def test_loss_decreases_with_training(self, adjacency):
        """Loss should decrease after a few optimisation steps."""
        torch.manual_seed(0)

        model = GAPQNet(
            num_keypoints=17, node_feature_dim=7,
            hidden_dim=32, num_heads=2, num_gat_layers=1,
            num_exercises=3, exercise_embed_dim=8, dropout=0.0,
        )
        criterion = GAPQNetLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        node_feats = torch.randn(16, 17, 7)
        exercise_ids = torch.zeros(16, dtype=torch.long)
        targets = {"quality_score": torch.ones(16, 1) * 0.8}

        initial_loss = None
        for step in range(20):
            optimizer.zero_grad()
            preds = model(node_feats, adjacency, exercise_ids)
            losses = criterion(preds, targets)
            losses["total_loss"].backward()
            optimizer.step()

            if step == 0:
                initial_loss = losses["total_loss"].item()

        final_loss = losses["total_loss"].item()
        assert final_loss < initial_loss


class TestNodeFeatures:
    """Test node feature construction."""

    def test_build_node_features_shape(self):
        """Node features should have shape (17, 7)."""
        kps = np.random.randn(17, 3).astype(np.float32)
        biomech = np.random.randn(57).astype(np.float32)

        node_feats = build_node_features(kps, biomech)
        assert node_feats.shape == (17, 7)

    def test_build_node_features_preserves_coords(self):
        """First 3 columns should be the original keypoint coords."""
        kps = np.random.randn(17, 3).astype(np.float32)
        biomech = np.random.randn(57).astype(np.float32)

        node_feats = build_node_features(kps, biomech)
        np.testing.assert_allclose(node_feats[:, :3], kps[:, :3], atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
