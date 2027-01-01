"""
poseguard.deployment.export_onnx
================================
Export PoseGuard models to ONNX format.

Supports:
  - GA-PQNet → ONNX (with dynamic batch)
  - Full pipeline profiling
"""

from __future__ import annotations

import logging
import os
import re
import time
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..data_conversion.skeleton_mapper import get_adjacency_matrix
from ..utils.config import GAPQNetConfig

logger = logging.getLogger(__name__)

# Read defaults from the canonical config dataclass so they stay in sync
# with the model definition automatically.
_DEFAULT_CFG = GAPQNetConfig()


def export_gapqnet_onnx(
    model: nn.Module,
    output_path: str,
    num_keypoints: int = _DEFAULT_CFG.num_keypoints,
    node_feature_dim: int = _DEFAULT_CFG.node_feature_dim,
    opset_version: int = 18,
    dynamic_batch: bool = True,
) -> str:
    """
    Export GA-PQNet to ONNX format.

    Parameters
    ----------
    model : GAPQNet
        Trained GA-PQNet model.
    output_path : str
        Path for the output .onnx file.
    num_keypoints : int
        Number of skeleton keypoints (default: from GAPQNetConfig).
    node_feature_dim : int
        Feature dimension per node (default: from GAPQNetConfig).
    opset_version : int
        ONNX opset version (17+ required -- LayerNorm is only natively
        exported from opset 17; the dynamo exporter defaults to 18).
    dynamic_batch : bool
        Allow variable batch size.

    Returns
    -------
    str
        Path to the exported ONNX file.
    """
    model.eval()
    device = next(model.parameters()).device

    # Create dummy inputs
    dummy_node_feats = torch.randn(1, num_keypoints, node_feature_dim, device=device)
    dummy_exercise = torch.zeros(1, dtype=torch.long, device=device)

    # The skeleton graph is baked into the exported model as a constant, so it
    # must be the same adjacency the model was trained with.
    wrapper_adj = torch.from_numpy(
        get_adjacency_matrix(num_keypoints=num_keypoints)
    ).float().to(device)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # We need a wrapper because ONNX doesn't handle dict outputs well
    class GAPQNetONNXWrapper(nn.Module):
        def __init__(self, gapqnet, adj_tensor):
            super().__init__()
            self.gapqnet = gapqnet
            self.register_buffer("wrapper_adj", adj_tensor)

        def forward(self, node_features, exercise_ids):
            out = self.gapqnet(node_features, self.wrapper_adj, exercise_ids)
            return (
                out["quality_score"],
                out["joint_attention"],
                out["aleatoric_uncertainty"],
            )

    wrapper = GAPQNetONNXWrapper(model, wrapper_adj)
    wrapper.eval()

    # Detect PyTorch version to choose the right ONNX export API.
    # The `dynamo=True` / `dynamic_shapes` API was introduced in
    # PyTorch 2.6.  The notebook pins torch 2.1.0 for mmcv wheel
    # compatibility, so we must fall back to the legacy TorchScript-
    # based export (using `dynamic_axes`) on older versions.
    _match = re.match(r"^(\d+)\.(\d+)", torch.__version__)
    _torch_version = (int(_match.group(1)), int(_match.group(2))) if _match else (2, 0)
    _use_dynamo = _torch_version >= (2, 6)

    if _use_dynamo:
        try:
            import onnxscript  # noqa: F401
        except ImportError:
            logger.warning(
                "torch>=2.6 detected but 'onnxscript' is not installed "
                "(required for the dynamo ONNX exporter) -- falling back "
                "to the legacy TorchScript-based exporter."
            )
            _use_dynamo = False

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*isinstance\(treespec, LeafSpec\).*",
            category=FutureWarning,
        )

        if _use_dynamo:
            # PyTorch >= 2.6: use the dynamo-based ONNX exporter
            dynamic_shapes = None
            if dynamic_batch:
                dynamic_shapes = {
                    "node_features": {0: "batch"},
                    "exercise_ids": {0: "batch"},
                }
            torch.onnx.export(
                wrapper,
                (dummy_node_feats, dummy_exercise),
                output_path,
                input_names=["node_features", "exercise_ids"],
                output_names=["quality_score", "joint_attention", "aleatoric_uncertainty"],
                dynamic_shapes=dynamic_shapes,
                opset_version=opset_version,
                do_constant_folding=True,
                dynamo=True,
                # Progress output contains emoji, which crashes the export on
                # Windows consoles that are not UTF-8.
                verbose=False,
            )
        else:
            # PyTorch < 2.6: use the legacy TorchScript-based exporter
            dynamic_axes = None
            if dynamic_batch:
                dynamic_axes = {
                    "node_features": {0: "batch"},
                    "exercise_ids": {0: "batch"},
                    "quality_score": {0: "batch"},
                    "joint_attention": {0: "batch"},
                    "aleatoric_uncertainty": {0: "batch"},
                }
            torch.onnx.export(
                wrapper,
                (dummy_node_feats, dummy_exercise),
                output_path,
                input_names=["node_features", "exercise_ids"],
                output_names=["quality_score", "joint_attention", "aleatoric_uncertainty"],
                dynamic_axes=dynamic_axes,
                opset_version=opset_version,
                do_constant_folding=True,
            )

    logger.info("GA-PQNet exported to ONNX: %s", output_path)

    # Verify
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        logger.info("ONNX model verification passed.")
    except ImportError:
        logger.warning("onnx package not available for verification.")
    except Exception as e:
        logger.error("ONNX verification failed: %s", e)

    return output_path





def benchmark_onnx_model(
    onnx_path: str,
    dummy_inputs: Dict[str, np.ndarray],
    num_warmup: int = 10,
    num_runs: int = 100,
    use_gpu: bool = True,
) -> Dict[str, float]:
    """
    Benchmark an ONNX model's inference speed.

    Parameters
    ----------
    onnx_path : str
        Path to the ONNX model.
    dummy_inputs : dict
        Maps input name → numpy array.
    num_warmup : int
        Warmup iterations.
    num_runs : int
        Timed iterations.
    use_gpu : bool
        Use CUDA EP if available.

    Returns
    -------
    dict
        mean_ms, std_ms, fps.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        logger.error("onnxruntime not installed.")
        return {}

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if use_gpu
        else ["CPUExecutionProvider"]
    )
    session = ort.InferenceSession(onnx_path, providers=providers)

    # Warmup
    for _ in range(num_warmup):
        session.run(None, dummy_inputs)

    # Benchmark
    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        session.run(None, dummy_inputs)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)

    lat = np.array(latencies)
    results = {
        "mean_ms": float(lat.mean()),
        "std_ms": float(lat.std()),
        "min_ms": float(lat.min()),
        "max_ms": float(lat.max()),
        "p95_ms": float(np.percentile(lat, 95)),
        "fps": float(1000.0 / lat.mean()),
    }

    logger.info(
        "ONNX benchmark: %.2f ms (±%.2f) → %.1f FPS",
        results["mean_ms"], results["std_ms"], results["fps"],
    )
    return results
