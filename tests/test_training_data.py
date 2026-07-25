"""Tests for the GA-PQNet training data contract."""

from __future__ import annotations

import json

import numpy as np
import torch

from poseguard.data_conversion.skeleton_mapper import get_adjacency_matrix
from poseguard.biomechanics.feature_extractor import BiomechanicalFeatureExtractor
from poseguard.datasets.coco_dataset import CocoPoseDataset
from poseguard.datasets.fit3d_dataset import Fit3DDataset
from poseguard.datasets.h36m_dataset import Human36MDataset
from poseguard.datasets.mendeley_dataset import MendeleyYogaDataset
from poseguard.training.train_gapqnet import load_gapqnet_data_from_path
from poseguard.deployment.export_onnx import export_gapqnet_onnx
from poseguard.models.gapqnet import GAPQNet, build_node_features

from tests._fixtures import make_standing_pose


def test_biomechanical_features_are_scale_stable():
    """Torso-relative features and derived CoM bounds should survive scaling."""
    pose = make_standing_pose()
    scaled_pose = pose.copy()
    scaled_pose[:, :2] *= 2.0

    original = BiomechanicalFeatureExtractor().extract(pose, 200, 240)
    scaled = BiomechanicalFeatureExtractor().extract(scaled_pose, 400, 480)

    np.testing.assert_allclose(original, scaled, atol=1e-5)


def test_biomechanical_features_use_torso_length_for_com_normalisation():
    """Changing image size should not change the CoM-normalised features."""
    pose = make_standing_pose()

    original = BiomechanicalFeatureExtractor().extract(pose, 200, 240)
    resized = BiomechanicalFeatureExtractor().extract(pose, 1000, 1200)

    np.testing.assert_allclose(original, resized, atol=1e-5)


def test_generic_loader_uses_folder_labels_and_sample_state(tmp_path):
    """Generic pose files should recognize wrong-step labels and isolate frames."""
    pose = make_standing_pose().reshape(-1).tolist()
    annotation_dir = tmp_path / "squat" / "Wrong_Steps"
    annotation_dir.mkdir(parents=True)
    annotation_path = annotation_dir / "sample.json"
    annotation_path.write_text(json.dumps({"joints": [pose, pose]}), encoding="utf-8")

    dataset = load_gapqnet_data_from_path(
        str(tmp_path),
        get_adjacency_matrix(),
    )

    assert len(dataset) == 2
    assert dataset.exercise_ids.tolist() == [1, 1]
    assert dataset.quality_scores.squeeze(-1).tolist() == [0.0, 0.0]
    assert torch_is_finite(dataset.node_features.numpy())


def test_generic_loader_converts_3d_frames_to_confident_2d_poses(tmp_path):
    """A joints3d_25 frame should not use its Z coordinate as confidence."""
    pose = make_standing_pose()
    pose_3d = np.column_stack([pose[:, :2], np.linspace(-2.0, 2.0, 17)])
    annotation_path = tmp_path / "pose.json"
    # quality_score is required so _infer_labels does not return None and
    # discard this sample.  The test's goal is to verify that the Z column
    # of joints3d_25 frames is NOT interpreted as keypoint confidence.
    annotation_path.write_text(
        json.dumps({
            "joints3d_25": [pose_3d.tolist() + [[0.0, 0.0, 0.0]] * 8],
            "quality_score": 1.0,
        }),
        encoding="utf-8",
    )

    dataset = load_gapqnet_data_from_path(
        str(annotation_path),
        get_adjacency_matrix(),
    )

    assert len(dataset) == 1
    assert np.all(dataset.node_features[0, :, 2].numpy() == pose[:, 2])


def test_coco_dataset_loads_person_annotations(tmp_path):
    """COCO records should be joined to images and reshaped to (17, 3)."""
    pose = make_standing_pose().reshape(-1).tolist()
    annotation_path = tmp_path / "person_keypoints.json"
    annotation_path.write_text(
        json.dumps({
            "images": [{"id": 4, "file_name": "frame.jpg", "width": 200, "height": 240}],
            "annotations": [{
                "id": 9,
                "image_id": 4,
                "category_id": 1,
                "num_keypoints": 17,
                "keypoints": pose,
                "bbox": [10, 20, 180, 210],
            }],
        }),
        encoding="utf-8",
    )

    dataset = CocoPoseDataset(str(tmp_path), str(annotation_path))

    assert len(dataset) == 1
    record = dataset[0]
    assert record["image"].endswith("frame.jpg")
    assert record["keypoints"].shape == (17, 3)
    assert record["bbox"].shape == (4,)


def test_fit3d_dataset_loads_keypoints_and_bbox(tmp_path):
    """Fit3D-style JSON records should be parsed into pose samples."""
    pose = make_standing_pose()
    ann_path = tmp_path / "fit3d.json"
    ann_path.write_text(json.dumps({"people": [{"keypoints": pose.tolist(), "bbox": [1, 2, 3, 4]}]}), encoding="utf-8")

    dataset = Fit3DDataset(str(tmp_path), str(ann_path))

    assert len(dataset) == 1
    record = dataset[0]
    assert record["keypoints"].shape == (17, 3)
    assert record["bbox"].shape == (4,)


def test_h36m_dataset_loads_pose_records(tmp_path):
    """Human3.6M-style JSON records should be parsed into pose samples."""
    pose = make_standing_pose()
    ann_path = tmp_path / "h36m.json"
    ann_path.write_text(json.dumps({"poses": [{"keypoints": pose.tolist(), "subject": "S1"}]}), encoding="utf-8")

    dataset = Human36MDataset(str(tmp_path), str(ann_path))

    assert len(dataset) == 1
    record = dataset[0]
    assert record["keypoints"].shape == (17, 3)
    assert record["subject"] == "S1"


def test_mendeley_dataset_loads_labels_and_images(tmp_path):
    """Mendeley-style JSON records should be parsed into labeled samples."""
    pose = make_standing_pose()
    ann_path = tmp_path / "labels.json"
    ann_path.write_text(json.dumps({"samples": [{"image": "tree_001.jpg", "keypoints": pose.tolist(), "label": "tree"}]}), encoding="utf-8")

    dataset = MendeleyYogaDataset(str(tmp_path), str(ann_path))

    assert len(dataset) == 1
    record = dataset[0]
    assert record["image"].endswith("tree_001.jpg")
    assert record["label"] == "tree"
    assert record["keypoints"].shape == (17, 3)


def test_onnx_export_matches_torch_output(tmp_path):
    """Exported ONNX output should stay close to the PyTorch path when runtime is available."""
    pytest = __import__("pytest")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    model = GAPQNet(num_keypoints=17, node_feature_dim=7, hidden_dim=16, num_heads=2, num_gat_layers=1, num_exercises=2, exercise_embed_dim=8, dropout=0.0, mc_dropout_samples=2)
    model.eval()

    pose = make_standing_pose()
    biomech = BiomechanicalFeatureExtractor().extract(pose, 200, 240)
    node_feats = build_node_features(pose, biomech)
    node_tensor = torch.from_numpy(node_feats).float().unsqueeze(0)
    adj = torch.from_numpy(get_adjacency_matrix()).float()
    ex_ids = torch.tensor([0], dtype=torch.long)

    with torch.no_grad():
        torch_out = model(node_tensor, adj, ex_ids)

    onnx_path = tmp_path / "gapqnet.onnx"
    export_gapqnet_onnx(model, str(onnx_path), num_keypoints=17, node_feature_dim=7)

    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {
        "node_features": node_tensor.numpy(),
        "exercise_ids": ex_ids.numpy(),
    }
    ort_outputs = session.run(None, ort_inputs)

    assert abs(float(ort_outputs[0][0, 0]) - float(torch_out["quality_score"][0, 0].numpy())) < 2e-2
    assert ort_outputs[1].shape == (1, 17)
    assert ort_outputs[2].shape == (1, 1)


def torch_is_finite(values: np.ndarray) -> bool:
    """Keep the assertions readable without exposing torch in this test."""
    return bool(np.isfinite(values).all())
