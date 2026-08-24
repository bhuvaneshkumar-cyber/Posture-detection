"""
Tests for the end-to-end PoseGuard Pipeline.

Validates initialization, frame processing, and graceful failure.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from unittest.mock import MagicMock, patch

from poseguard.models.pipeline import PoseGuardPipeline
from ._fixtures import make_standing_pose as _make_standing_pose


@pytest.fixture
def mock_pipeline():
    """Create a pipeline with mocked neural networks but real logic."""
    
    detector = MagicMock()
    detector.detect.return_value = [{"bbox": (10, 10, 100, 100), "confidence": 0.99, "area": 8100}]
    detector.detect_single.return_value = (10, 10, 100, 100)
    
    estimator = MagicMock()
    # Use biologically plausible data instead of random noise
    estimator.estimate.return_value = _make_standing_pose()
    
    gapqnet = MagicMock()
    gapqnet.predict_with_uncertainty.return_value = {
        "quality_score": torch.tensor([[0.9]]),
        "joint_attention": torch.ones(1, 17) / 17,
        "total_uncertainty": torch.tensor([[0.05]]),
        "gat_attention": None,
        "exercise_gate": None
    }
            
    pipeline = PoseGuardPipeline(
        detector=detector,
        pose_estimator=estimator,
        gapqnet=gapqnet,
        device="cpu"
    )
        
    return pipeline


class TestPipeline:
    """Test suite for PoseGuardPipeline."""

    def test_pipeline_initialization(self, mock_pipeline):
        """Pipeline should initialize properly with components."""
        assert mock_pipeline.detector is not None
        assert mock_pipeline.pose_estimator is not None
        assert mock_pipeline.biomech_extractor is not None

    def test_process_empty_frame(self, mock_pipeline):
        """Pipeline should handle empty frames gracefully."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Override detector to return empty
        mock_pipeline.detector.detect_single.return_value = None
        
        result_frame, metrics = mock_pipeline.process_frame(frame)
        
        assert result_frame.shape == frame.shape
        assert "latency_ms" in metrics

    def test_process_valid_frame(self, mock_pipeline):
        """Pipeline should process a valid frame and return metrics."""
        # Use a solid image instead of random noise
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 128

        result_frame, metrics = mock_pipeline.process_frame(frame, visualize=False)

        assert result_frame is frame
        assert "latency_ms" in metrics
        assert "biomech_features" in metrics
        assert metrics["biomech_features"] is not None
        assert not np.any(np.isnan(metrics["biomech_features"]))
        # New: with no reference_poses configured, the pipeline falls back to
        # a placeholder feedback (warn + placeholder mode). Verify it.
        assert "feedback" in metrics
        assert metrics["feedback"] is not None
        assert "no reference" in metrics["feedback"].overall_summary

    @patch("torch.cuda.is_available", return_value=False)
    def test_cpu_fallback_for_unavailable_cuda(self, mock_cuda, mock_pipeline):
        """A CUDA request should be safe on a CPU-only host."""
        mock_pipeline.device = "cpu"
        cpu_pipeline = PoseGuardPipeline(
            detector=None,
            pose_estimator=None,
            gapqnet=None,
            device="cuda:0",
        )
        assert cpu_pipeline.device == "cpu"

    def test_multiple_detections_are_explicitly_collapsed(self, mock_pipeline, caplog):
        """The pipeline should warn when selecting one of multiple people."""
        mock_pipeline.detector.detect.return_value = [
            {"bbox": (1, 2, 30, 40), "confidence": 0.95},
            {"bbox": (50, 60, 90, 100), "confidence": 0.80},
        ]
        mock_pipeline.detector.detect_single.return_value = (999, 999, 999, 999)

        with caplog.at_level("WARNING"):
            _, metrics = mock_pipeline.process_frame(
                np.zeros((100, 100, 3), dtype=np.uint8),
                visualize=False,
            )

        assert metrics["bbox"] == (1, 2, 30, 40)
        assert any("processing the highest-confidence person only" in record.message
                   for record in caplog.records)

    def test_invalid_pose_is_skipped(self, mock_pipeline):
        """Malformed estimator output should produce a timed empty result."""
        mock_pipeline.pose_estimator.estimate.return_value = np.zeros((5, 3))

        _, metrics = mock_pipeline.process_frame(
            np.zeros((100, 100, 3), dtype=np.uint8),
            visualize=False,
        )

        assert metrics["keypoints"] is None
        assert metrics["biomech_features"] is None
        assert metrics["latency_ms"] > 0

    def test_low_confidence_pose_remains_finite(self, mock_pipeline):
        """Low-confidence keypoints should not create NaN model inputs."""
        low_confidence_pose = _make_standing_pose()
        low_confidence_pose[:, 2] = 0.0
        mock_pipeline.pose_estimator.estimate.return_value = low_confidence_pose

        _, metrics = mock_pipeline.process_frame(
            np.zeros((100, 100, 3), dtype=np.uint8),
            visualize=False,
        )

        assert metrics["biomech_features"] is not None
        assert np.isfinite(metrics["biomech_features"]).all()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
