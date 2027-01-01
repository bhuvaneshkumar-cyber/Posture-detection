"""
Tests for the Mendeley Yoga conversion path.

Focus: the dataset layout is discovered rather than hardcoded, and every
image ends up with the correct posture-quality label and a COCO file whose
images[] and annotations[] stay in sync.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

cv2 = pytest.importorskip("cv2")

from poseguard.data_conversion.convert_mendeley import (  # noqa: E402
    convert_mendeley_yoga,
    find_asana_root,
    merge_quality_labels_into_coco,
    quality_from_name,
    resolve_asana_id,
)

ASANAS = ["Tadasana", "Bhujangasana"]


def _make_dataset(root, wrapper="images", step_word="Step"):
    """Build a miniature Mendeley-style tree of 1-image folders."""
    base = os.path.join(root, wrapper) if wrapper else root
    for asana in ASANAS:
        for verdict in ("Right", "Wrong"):
            folder = os.path.join(base, asana, f"{asana} {verdict} {step_word}")
            os.makedirs(folder, exist_ok=True)
            img = np.full((64, 48, 3), 127, dtype=np.uint8)
            cv2.imwrite(os.path.join(folder, f"{asana}_{verdict}_001.jpg"), img)
    return base


def _fake_extractor(_img):
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[:, 0] = np.linspace(5, 40, 17)
    kps[:, 1] = np.linspace(5, 60, 17)
    kps[:, 2] = 0.9
    return kps


class TestQualityFromName:
    def test_asana_prefixed_folders(self):
        assert quality_from_name("Tadasana Right Step") is True
        assert quality_from_name("Tadasana Wrong Step") is False

    def test_naming_variants(self):
        for name in ("Right_Steps", "right steps", "Correct Postures"):
            assert quality_from_name(name) is True
        for name in ("Wrong_Steps", "incorrect", "Improper Form"):
            assert quality_from_name(name) is False

    def test_unknown_returns_none(self):
        assert quality_from_name("Tadasana") is None
        assert quality_from_name("extras") is None

    def test_incorrect_token_wins_over_correct(self):
        # "wrong" must not be overridden by an incidental "right" elsewhere.
        assert quality_from_name("Bharadvajasana Right-side Wrong Step") is False


class TestFindAsanaRoot:
    def test_finds_root_through_wrapper_dir(self, tmp_path):
        expected = _make_dataset(str(tmp_path), wrapper="images")
        assert str(find_asana_root(str(tmp_path))) == expected

    def test_finds_root_with_no_wrapper(self, tmp_path):
        expected = _make_dataset(str(tmp_path), wrapper="")
        assert str(find_asana_root(str(tmp_path))) == expected

    def test_finds_root_through_deep_nesting(self, tmp_path):
        expected = _make_dataset(
            str(tmp_path), wrapper=os.path.join("Yoga Postures Dataset", "Images")
        )
        assert str(find_asana_root(str(tmp_path))) == expected

    def test_returns_none_when_no_quality_folders(self, tmp_path):
        os.makedirs(tmp_path / "images" / "Tadasana" / "misc")
        assert find_asana_root(str(tmp_path)) is None

    def test_returns_none_for_missing_path(self, tmp_path):
        assert find_asana_root(str(tmp_path / "does_not_exist")) is None


class TestResolveAsanaId:
    def test_known_asana_keeps_canonical_id(self):
        assert resolve_asana_id("Tadasana", {}) == 7
        assert resolve_asana_id("tadasana", {}) == 7
        assert resolve_asana_id("Viparita Karani", {}) == 9  # underscore variant

    def test_unknown_asana_gets_stable_new_id(self):
        dynamic = {}
        first = resolve_asana_id("Trikonasana", dynamic)
        assert first >= 10
        assert resolve_asana_id("Trikonasana", dynamic) == first


class TestConvertMendeleyYoga:
    def test_labels_and_coco_integrity(self, tmp_path):
        _make_dataset(str(tmp_path))
        out_dir = str(tmp_path / "converted")

        stats = convert_mendeley_yoga(
            dataset_root=str(tmp_path),
            output_dir=out_dir,
            pose_extractor=_fake_extractor,
        )

        assert stats["total_images"] == 4
        assert stats["correct"] == 2
        assert stats["incorrect"] == 2
        assert stats["no_detection"] == 0

        with open(os.path.join(out_dir, "annotations.json")) as f:
            coco = json.load(f)

        # One annotation per image, ids paired -- an extraction failure must
        # never leave an image record without its annotation.
        assert len(coco["images"]) == len(coco["annotations"]) == 4
        assert {a["image_id"] for a in coco["annotations"]} == {i["id"] for i in coco["images"]}

        by_file = {i["id"]: i["file_name"] for i in coco["images"]}
        for ann in coco["annotations"]:
            expected = 1.0 if "Right" in by_file[ann["image_id"]] else 0.0
            assert ann["quality_score"] == expected
            assert len(ann["keypoints"]) == 51
            assert ann["num_keypoints"] == 17

    def test_extractor_failure_still_records_annotation(self, tmp_path):
        _make_dataset(str(tmp_path))
        out_dir = str(tmp_path / "converted")
        calls = []

        def boom_once(img):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("detector exploded")
            return _fake_extractor(img)

        stats = convert_mendeley_yoga(
            dataset_root=str(tmp_path), output_dir=out_dir, pose_extractor=boom_once
        )

        assert stats["total_images"] == 4
        assert stats["no_detection"] == 1

        with open(os.path.join(out_dir, "annotations.json")) as f:
            coco = json.load(f)
        assert len(coco["images"]) == len(coco["annotations"]) == 4
        # The label survives on the image whose extraction failed.
        assert sorted(a["quality_score"] for a in coco["annotations"]) == [0.0, 0.0, 1.0, 1.0]

    def test_total_extractor_failure_raises_and_writes_nothing(self, tmp_path):
        """A dead pose model must not look like a finished conversion."""
        _make_dataset(str(tmp_path))
        out_dir = tmp_path / "converted"
        with pytest.raises(RuntimeError, match="No keypoints were extracted"):
            convert_mendeley_yoga(
                dataset_root=str(tmp_path), output_dir=str(out_dir),
                pose_extractor=lambda _img: np.zeros((17, 3), dtype=np.float32),
            )
        assert not (out_dir / "annotations.json").exists()

    def test_frames_are_written_in_numeric_order(self, tmp_path):
        folder = tmp_path / "images" / "Tadasana" / "Tadasana Right Step"
        folder.mkdir(parents=True)
        for name in ("f10.jpg", "f2.jpg", "f1.jpg"):
            cv2.imwrite(str(folder / name), np.zeros((8, 8, 3), dtype=np.uint8))
        out_dir = str(tmp_path / "converted")
        convert_mendeley_yoga(str(tmp_path), out_dir, pose_extractor=_fake_extractor)
        with open(os.path.join(out_dir, "annotations.json")) as f:
            names = [os.path.basename(i["file_name"]) for i in json.load(f)["images"]]
        assert names == ["f1.jpg", "f2.jpg", "f10.jpg"]

    def test_unlabeled_folders_are_skipped_not_guessed(self, tmp_path):
        base = _make_dataset(str(tmp_path))
        stray = os.path.join(base, "Tadasana", "unsorted")
        os.makedirs(stray)
        cv2.imwrite(
            os.path.join(stray, "mystery.jpg"), np.zeros((32, 32, 3), dtype=np.uint8)
        )

        stats = convert_mendeley_yoga(
            dataset_root=str(tmp_path),
            output_dir=str(tmp_path / "converted"),
            pose_extractor=_fake_extractor,
        )

        assert stats["unlabeled"] == 1
        assert stats["total_images"] == 4  # the stray image is not labelled

    def test_quality_labels_merge_into_coco(self, tmp_path):
        _make_dataset(str(tmp_path))
        out_dir = str(tmp_path / "converted")
        convert_mendeley_yoga(
            dataset_root=str(tmp_path), output_dir=out_dir, pose_extractor=_fake_extractor
        )

        merged_path = merge_quality_labels_into_coco(out_dir)
        with open(merged_path) as f:
            merged = json.load(f)

        assert len(merged["annotations"]) == 4
        for ann in merged["annotations"]:
            assert ann["quality_score"] in (0.0, 1.0)
            assert "exercise_id" in ann

    def test_missing_dataset_raises_clear_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Could not locate any asana folders"):
            convert_mendeley_yoga(
                dataset_root=str(tmp_path / "nope"), output_dir=str(tmp_path / "out")
            )


class TestEndToEndLabelsReachTheModel:
    """Right/Wrong folder names must survive all the way to the training tensors."""

    def test_folder_labels_become_quality_targets(self, tmp_path):
        from poseguard.data_conversion.skeleton_mapper import get_adjacency_matrix
        from poseguard.training.train_gapqnet import load_gapqnet_data_from_path

        # The layout as it actually ships:
        #   mendeley_yoga/images/<Asana>/<Asana Right Step | Asana Wrong Step>
        for asana in ("Tadasana", "Bhujangasana"):
            for verdict in ("Right", "Wrong"):
                folder = tmp_path / "mendeley_yoga" / "images" / asana / f"{asana} {verdict} Step"
                folder.mkdir(parents=True)
                for n in range(3):
                    cv2.imwrite(
                        str(folder / f"{n}.jpg"),
                        np.full((256, 256, 3), 120, dtype=np.uint8),
                    )

        out_dir = str(tmp_path / "mendeley_converted")
        convert_mendeley_yoga(
            dataset_root=str(tmp_path), output_dir=out_dir, pose_extractor=_fake_extractor
        )
        merged = merge_quality_labels_into_coco(out_dir)

        dataset = load_gapqnet_data_from_path(merged, get_adjacency_matrix())
        quality = dataset.quality_scores.numpy().reshape(-1)

        assert len(dataset) == 12
        assert int((quality == 1.0).sum()) == 6
        assert int((quality == 0.0).sum()) == 6
        # Canonical YOGA_ASANAS ids, not a collapsed default of 0.
        assert sorted(set(dataset.exercise_ids.numpy().tolist())) == [2, 7]
        assert tuple(dataset.node_features.shape) == (12, 17, 7)
        # Real confidences, not COCO 0/1/2 visibility flags.
        np.testing.assert_allclose(dataset.node_features[:, :, 2].numpy(), 0.9, atol=1e-6)
        assert len(set(dataset.groups)) == 4  # one per step folder
