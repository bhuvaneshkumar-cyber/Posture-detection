"""
tests/test_onnx_parity.py
=========================
Standalone ONNX parity tests for GA-PQNet.

Verifies that the ONNX export of GA-PQNet is numerically equivalent
to the PyTorch forward pass.

Tests
-----
- Quality score parity
- Joint attention parity
- Uncertainty output shape and non-negativity
- Batched forward parity (batch=4)
- Determinism: two ORT runs give identical results

All tests are skipped gracefully when ``onnx`` or ``onnxruntime`` are not
installed.

Tolerance note
--------------
Exporter drift is ~1e-7. An earlier version of this file accepted 2e-2, which
hid that the export was using a fully connected graph instead of the skeleton.
Do not loosen ABS_TOL to make a failure go away.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

import onnxruntime as ort  # noqa: E402

from poseguard.biomechanics.feature_extractor import BiomechanicalFeatureExtractor
from poseguard.data_conversion.skeleton_mapper import get_adjacency_matrix
from poseguard.deployment.export_onnx import export_gapqnet_onnx
from poseguard.models.gapqnet import GAPQNet, build_node_features
from ._fixtures import make_standing_pose

NUM_KP = 17
NODE_FEATURE_DIM = 7
HIDDEN_DIM = 16
NUM_HEADS = 2
NUM_GAT_LAYERS = 1
NUM_EXERCISES = 3
EXERCISE_EMBED_DIM = 8
ABS_TOL = 1e-5


@pytest.fixture(scope="module")
def model():
    """Small GA-PQNet in eval mode (dropout=0 for determinism)."""
    net = GAPQNet(
        num_keypoints=NUM_KP,
        node_feature_dim=NODE_FEATURE_DIM,
        hidden_dim=HIDDEN_DIM,
        num_heads=NUM_HEADS,
        num_gat_layers=NUM_GAT_LAYERS,
        num_exercises=NUM_EXERCISES,
        exercise_embed_dim=EXERCISE_EMBED_DIM,
        dropout=0.0,
        mc_dropout_samples=1,
    )
    net.eval()
    return net


@pytest.fixture(scope="module")
def onnx_session(tmp_path_factory, model):
    """Export the model to ONNX and return an ORT InferenceSession."""
    tmp = tmp_path_factory.mktemp("onnx")
    onnx_path = tmp / "gapqnet_parity.onnx"
    export_gapqnet_onnx(model, str(onnx_path), num_keypoints=NUM_KP, node_feature_dim=NODE_FEATURE_DIM)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return session


@pytest.fixture(scope="module")
def sample_inputs():
    """Return a single-sample set of model inputs."""
    pose = make_standing_pose()
    biomech = BiomechanicalFeatureExtractor().extract(pose, 200, 240)
    node_feats = build_node_features(pose, biomech)
    node_tensor = torch.from_numpy(node_feats).float().unsqueeze(0)  # (1, 17, 7)
    adj = torch.from_numpy(get_adjacency_matrix()).float()            # (17, 17)
    ex_ids = torch.tensor([0], dtype=torch.long)                      # (1,)
    return node_tensor, adj, ex_ids


def test_quality_score_parity(model, onnx_session, sample_inputs):
    """PyTorch and ONNX quality scores must agree within ABS_TOL."""
    node_tensor, adj, ex_ids = sample_inputs
    with torch.no_grad():
        torch_out = model(node_tensor, adj, ex_ids)
    torch_quality = float(torch_out["quality_score"][0, 0].numpy())

    ort_inputs = {"node_features": node_tensor.numpy(), "exercise_ids": ex_ids.numpy()}
    ort_out = onnx_session.run(None, ort_inputs)
    ort_quality = float(ort_out[0][0, 0])

    assert abs(ort_quality - torch_quality) < ABS_TOL, (
        f"Quality score mismatch: PyTorch={torch_quality:.6f}, ONNX={ort_quality:.6f}, "
        f"diff={abs(ort_quality - torch_quality):.2e} > {ABS_TOL}"
    )


def test_joint_attention_parity(model, onnx_session, sample_inputs):
    """ONNX joint attention must be (1, 17) and match PyTorch."""
    node_tensor, adj, ex_ids = sample_inputs
    ort_inputs = {"node_features": node_tensor.numpy(), "exercise_ids": ex_ids.numpy()}
    ort_out = onnx_session.run(None, ort_inputs)
    assert ort_out[1].shape == (1, NUM_KP), (
        f"Attention shape mismatch: expected (1, {NUM_KP}), got {ort_out[1].shape}"
    )
    with torch.no_grad():
        torch_out = model(node_tensor, adj, ex_ids)
    np.testing.assert_allclose(
        ort_out[1], torch_out["joint_attention"].numpy(), atol=ABS_TOL
    )


def test_uncertainty_output_shape_and_sign(onnx_session, sample_inputs):
    """ONNX uncertainty output must be (1, 1) and non-negative."""
    node_tensor, _adj, ex_ids = sample_inputs
    ort_inputs = {"node_features": node_tensor.numpy(), "exercise_ids": ex_ids.numpy()}
    ort_out = onnx_session.run(None, ort_inputs)
    assert ort_out[2].shape == (1, 1), (
        f"Uncertainty shape mismatch: expected (1, 1), got {ort_out[2].shape}"
    )
    assert float(ort_out[2][0, 0]) >= 0.0, "Uncertainty must be non-negative"


def test_ort_is_deterministic(onnx_session, sample_inputs):
    """Two consecutive ORT runs on the same input must return identical results."""
    node_tensor, _adj, ex_ids = sample_inputs
    ort_inputs = {"node_features": node_tensor.numpy(), "exercise_ids": ex_ids.numpy()}
    out_a = onnx_session.run(None, ort_inputs)
    out_b = onnx_session.run(None, ort_inputs)
    np.testing.assert_array_equal(out_a[0], out_b[0], err_msg="ORT quality score is not deterministic")
    np.testing.assert_array_equal(out_a[1], out_b[1], err_msg="ORT attention is not deterministic")
    np.testing.assert_array_equal(out_a[2], out_b[2], err_msg="ORT uncertainty is not deterministic")


def test_batched_parity(model, onnx_session, sample_inputs):
    """PyTorch and ONNX quality scores must agree for a 4-sample batch."""
    single_node, adj, _ = sample_inputs
    batch_size = 4
    node_batch = single_node.repeat(batch_size, 1, 1)         # (4, 17, 7)
    ex_ids_batch = torch.zeros(batch_size, dtype=torch.long)  # (4,)

    with torch.no_grad():
        torch_out = model(node_batch, adj, ex_ids_batch)
    torch_scores = torch_out["quality_score"][:, 0].numpy()

    # The adjacency matrix is baked into the ONNX graph as a constant at
    # export time. Only node_features and exercise_ids are dynamic inputs.
    ort_inputs = {
        "node_features": node_batch.numpy(),
        "exercise_ids": ex_ids_batch.numpy(),
    }
    ort_out = onnx_session.run(None, ort_inputs)
    ort_scores = ort_out[0][:, 0]

    np.testing.assert_allclose(
        ort_scores, torch_scores, atol=ABS_TOL,
        err_msg=f"Batched quality score parity failed (atol={ABS_TOL})",
    )
