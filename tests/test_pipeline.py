"""
Tests for the end-to-end PoseGuard Pipeline.

Validates initialization, frame processing, and graceful failure.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from unittest.mock import MagicMock

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from poseguard.models.pipeline import PoseGuardPipeline
from test_biomechanics import _make_standing_pose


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

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
