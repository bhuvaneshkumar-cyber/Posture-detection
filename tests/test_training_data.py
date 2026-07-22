"""Tests for the GA-PQNet training data contract."""

from __future__ import annotations

import json

import numpy as np

from poseguard.data_conversion.skeleton_mapper import get_adjacency_matrix
from poseguard.biomechanics.feature_extractor import BiomechanicalFeatureExtractor
from poseguard.datasets.coco_dataset import CocoPoseDataset
from poseguard.training.train_gapqnet import load_gapqnet_data_from_path

from tests._fixtures import make_standing_pose


def test_biomechanical_features_are_scale_stable():
    """Torso-relative features and derived CoM bounds should survive scaling."""
    pose = make_standing_pose()
    scaled_pose = pose.copy()
    scaled_pose[:, :2] *= 2.0

    original = BiomechanicalFeatureExtractor().extract(pose, 200, 240)
    scaled = BiomechanicalFeatureExtractor().extract(scaled_pose, 400, 480)

    np.testing.assert_allclose(original, scaled, atol=1e-5)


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
    annotation_path.write_text(
        json.dumps({"joints3d_25": [pose_3d.tolist() + [[0.0, 0.0, 0.0]] * 8]}),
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


def torch_is_finite(values: np.ndarray) -> bool:
    """Keep the assertions readable without exposing torch in this test."""
    return bool(np.isfinite(values).all())
