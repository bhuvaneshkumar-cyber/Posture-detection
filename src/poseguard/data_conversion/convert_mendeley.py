"""
poseguard.data_conversion.convert_mendeley
==========================================
Convert Mendeley Yoga dataset to COCO JSON + Ultralytics formats.

The Mendeley Yoga dataset ("Yoga for all") contains:
  - 11,344 images (256×256) of 10 asanas
  - Right Steps / Wrong Steps subfolders per asana
  - No pre-existing keypoint annotations

Strategy:
  1. Use a pretrained RTMPose/YOLO-pose to extract pseudo-labels.
  2. Store as COCO JSON (for research evaluation).
  3. Store as Ultralytics YOLO Pose txt (for YOLO training).
  4. Attach correct/incorrect labels for posture quality training.
"""

from __future__ import annotations

import json
import os
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ── Asana name mapping ──────────────────────────────────────────────

YOGA_ASANAS = [
    "Anantasana",
    "Ardhakati_Chakrasana",
    "Bhujangasana",
    "Kati_Chakrasana",
    "Marjariasana",
    "Parvatasana",
    "Sarvangasana",
    "Tadasana",
    "Vajrasana",
    "Viparita_Karani",
]

ASANA_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(YOGA_ASANAS)}

# Folder-name tokens that mark a correct vs incorrect execution of an asana.
# Matched as substrings so "Tadasana Right Step", "Right_Steps", "right" and
# "Correct Postures" all resolve the same way.
CORRECT_TOKENS = ("right", "correct", "good", "proper")
INCORRECT_TOKENS = ("wrong", "incorrect", "bad", "improper")

# "Anantasana_Right_Step" and "anantasana right step" must compare equal.
_NORMALISE_RE = re.compile(r"[\s_\-]+")


def _normalise(name: str) -> str:
    """Lowercase a folder name and strip spaces/underscores/hyphens."""
    return _NORMALISE_RE.sub("", name).lower()


_ASANA_LOOKUP: Dict[str, int] = {_normalise(n): i for i, n in enumerate(YOGA_ASANAS)}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def quality_from_name(name: str) -> Optional[bool]:
    """
    Infer correct (True) / incorrect (False) / unknown (None) from a folder
    name, by substring token match rather than exact equality.

    Incorrect tokens are checked first: "Wrong Step" folders in some Mendeley
    mirrors are nested under a parent whose name also contains the asana's
    "right" spelling, and a false "correct" label is the more damaging error
    (it teaches the model that a bad posture is a good one).
    """
    lowered = name.lower()
    if any(token in lowered for token in INCORRECT_TOKENS):
        return False
    if any(token in lowered for token in CORRECT_TOKENS):
        return True
    return None


def find_asana_root(dataset_root: str, max_depth: int = 5) -> Optional[Path]:
    """
    Locate the directory whose children are the per-asana folders, without
    assuming any fixed dataset layout.

    Real Mendeley mirrors differ in how deeply the asanas are buried --
    ``<root>/<asana>/<asana Right Step>``,
    ``<root>/images/<asana>/<asana Wrong Step>``,
    ``<root>/Yoga Postures Dataset/Images/<asana>/Right Steps`` all occur.
    Rather than hardcoding one of them (which silently yields an empty
    dataset when the layout differs), breadth-first search for the first
    directory that has at least one child containing a right/wrong-style
    subfolder, and treat that directory as the asana root.

    Returns
    -------
    Path or None
        The asana root, or None if no matching layout was found within
        ``max_depth`` levels.
    """
    root = Path(dataset_root)
    if not root.is_dir():
        return None

    def subdirs(directory: Path) -> List[Path]:
        try:
            return sorted(d for d in directory.iterdir() if d.is_dir())
        except OSError as e:
            logger.debug("Cannot list %s: %s", directory, e)
            return []

    def has_quality_child(directory: Path) -> bool:
        return any(quality_from_name(d.name) is not None for d in subdirs(directory))

    frontier = [root]
    for _ in range(max_depth):
        if not frontier:
            break
        next_frontier: List[Path] = []
        for candidate in frontier:
            children = subdirs(candidate)
            if any(has_quality_child(child) for child in children):
                return candidate
            next_frontier.extend(children)
        frontier = next_frontier

    return None


def resolve_asana_id(folder_name: str, dynamic_ids: Dict[str, int]) -> int:
    """
    Map an asana folder name to a stable exercise id.

    Known asanas keep their canonical ``YOGA_ASANAS`` index so ids stay
    comparable across runs and datasets. Anything unrecognised gets the next
    free id instead of being dropped -- an unexpected folder name should cost
    its canonical id, not its whole set of images.
    """
    key = _normalise(folder_name)
    if key in _ASANA_LOOKUP:
        return _ASANA_LOOKUP[key]
    if key not in dynamic_ids:
        dynamic_ids[key] = len(YOGA_ASANAS) + len(dynamic_ids)
        logger.warning(
            "Unrecognised asana folder %r -- assigning exercise_id=%d. Add it "
            "to YOGA_ASANAS if it should have a canonical id.",
            folder_name, dynamic_ids[key],
        )
    return dynamic_ids[key]


def convert_mendeley_yoga(
    dataset_root: str,
    output_dir: str,
    pose_extractor=None,
    extract_keypoints: bool = True,
) -> Dict[str, int]:
    """
    Convert Mendeley Yoga dataset to COCO JSON format.

    Parameters
    ----------
    dataset_root : str
        Root directory of the extracted Mendeley dataset. The per-asana
        folders are discovered underneath it (see ``find_asana_root``), so
        pointing at the dataset root, its ``images/`` subfolder, or a
        differently-named mirror all work.
    output_dir : str
        Output directory for converted data.
    pose_extractor : callable, optional
        A function that takes an image (np.ndarray) and returns
        keypoints (17, 3).  If None, keypoints are not extracted.
    extract_keypoints : bool
        Whether to run pose extraction.

    Returns
    -------
    dict
        Statistics.
    """
    os.makedirs(output_dir, exist_ok=True)
    annotations_list: List[dict] = []
    images_list: List[dict] = []
    categories = [{
        "id": 1,
        "name": "person",
        "supercategory": "person",
        "keypoints": [
            "nose", "left_eye", "right_eye", "left_ear", "right_ear",
            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
            "left_wrist", "right_wrist", "left_hip", "right_hip",
            "left_knee", "right_knee", "left_ankle", "right_ankle",
        ],
        "skeleton": [
            [0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],
            [6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16],
        ],
    }]

    # Also build a quality labels file
    quality_labels: List[dict] = []

    img_id = 0
    ann_id = 0
    stats = {
        "total_images": 0,
        "correct": 0,
        "incorrect": 0,
        "no_detection": 0,
        "unlabeled": 0,
        "errors": 0,
    }

    # Traverse dataset structure. The asana root is discovered rather than
    # assumed, so an extra wrapper directory (e.g. ".../images/") or a
    # renamed dataset folder does not silently produce an empty conversion.
    asana_root = find_asana_root(dataset_root)
    if asana_root is None:
        raise FileNotFoundError(
            f"Could not locate any asana folders under {dataset_root!r}. "
            "Expected a directory whose children are asana folders, each "
            "holding right/wrong-style subfolders (e.g. "
            "'<root>/images/Tadasana/Tadasana Right Step'). Check the path "
            "and that the dataset is fully extracted."
        )
    logger.info("Discovered asana root: %s", asana_root)
    stats["asana_root"] = str(asana_root)

    dynamic_ids: Dict[str, int] = {}
    asana_dirs = sorted(d for d in asana_root.iterdir() if d.is_dir())

    for asana_dir in asana_dirs:
        asana_name = asana_dir.name
        exercise_id = resolve_asana_id(asana_name, dynamic_ids)

        # Walk the whole asana subtree: the right/wrong marker may sit on the
        # immediate child ("Tadasana Right Step") or further down, and some
        # mirrors add an extra level in between.
        for current_dir, _, filenames in os.walk(asana_dir):
            current = Path(current_dir)
            # Frame order (2 before 10): split_train_val holds out a contiguous
            # block per folder and relies on neighbours being adjacent.
            image_files = sorted(
                (
                    current / f for f in filenames
                    if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
                ),
                key=lambda p: [
                    (0, int(part), "") if part.isdecimal() else (1, 0, part)
                    for part in re.split(r"(\d+)", p.name)
                ],
            )
            if not image_files:
                continue

            # Infer the label from the path *below* the asana folder, so the
            # asana's own name can never be mistaken for a quality token.
            rel_parts = current.relative_to(asana_dir).parts
            is_correct: Optional[bool] = None
            for part in rel_parts:
                verdict = quality_from_name(part)
                if verdict is not None:
                    is_correct = verdict
                    break

            if is_correct is None:
                logger.warning(
                    "No right/wrong marker in %s -- %d image(s) skipped "
                    "(cannot label posture quality).",
                    current, len(image_files),
                )
                stats["unlabeled"] += len(image_files)
                continue

            for img_path in tqdm(
                image_files,
                desc=f"{asana_name}/{'/'.join(rel_parts) or '.'}",
                leave=False,
            ):
                try:
                    img = cv2.imread(str(img_path))
                except Exception as e:  # unreadable/corrupt file
                    logger.warning("Failed to read %s: %s", img_path, e)
                    stats["errors"] += 1
                    continue
                if img is None:
                    logger.debug("cv2 could not decode %s -- skipping.", img_path)
                    stats["errors"] += 1
                    continue

                h, w = img.shape[:2]
                img_id += 1
                stats["total_images"] += 1

                # Image record
                rel_path = img_path.relative_to(asana_root)
                images_list.append({
                    "id": img_id,
                    "file_name": rel_path.as_posix(),
                    "width": w,
                    "height": h,
                })

                # Extract keypoints
                keypoints_flat = [0] * 51  # Default: no keypoints
                scores = [0.0] * 17
                num_kps = 0
                bbox = [0, 0, w, h]

                if extract_keypoints and pose_extractor is not None:
                    try:
                        kps = pose_extractor(img)  # (17, 3)
                    except Exception as e:
                        # Record the sample with zero keypoints instead of
                        # bailing out: an early `continue` here would leave
                        # the image record above without its annotation,
                        # desynchronising images[] from annotations[] and
                        # corrupting the COCO file.
                        logger.warning("Keypoint extraction failed for %s: %s", img_path, e)
                        kps = None

                    if kps is not None and np.shape(kps) == (17, 3):
                        kps = np.asarray(kps, dtype=np.float32)
                        keypoints_flat = []
                        scores = kps[:, 2].tolist()
                        for k in range(17):
                            conf = float(kps[k, 2])
                            visibility = 0 if conf < 0.1 else int(conf > 0.3) + 1
                            keypoints_flat.extend([float(kps[k, 0]), float(kps[k, 1]), visibility])
                            if visibility > 0:
                                num_kps += 1

                        # Compute tight bbox from keypoints
                        visible = kps[kps[:, 2] > 0.3]
                        if len(visible) > 0:
                            x_min = float(visible[:, 0].min())
                            y_min = float(visible[:, 1].min())
                            x_max = float(visible[:, 0].max())
                            y_max = float(visible[:, 1].max())
                            pad = max(x_max - x_min, y_max - y_min) * 0.1
                            bbox = [
                                max(0, x_min - pad),
                                max(0, y_min - pad),
                                min(w, x_max - x_min + 2 * pad),
                                min(h, y_max - y_min + 2 * pad),
                            ]

                if num_kps == 0 and extract_keypoints:
                    stats["no_detection"] += 1

                quality_score = 1.0 if is_correct else 0.0

                ann_id += 1
                annotations_list.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "keypoints": keypoints_flat,
                    # COCO visibility flags lose the confidence the model is
                    # fed at inference, so keep the real values alongside.
                    "keypoint_scores": scores,
                    "num_keypoints": num_kps,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                    "exercise_id": exercise_id,
                    "exercise_name": asana_name,
                    "quality_score": quality_score,
                })

                # Quality label
                quality_labels.append({
                    "image_id": img_id,
                    "asana": asana_name,
                    "asana_id": exercise_id,
                    "is_correct": is_correct,
                    "quality_score": quality_score,
                })

                if is_correct:
                    stats["correct"] += 1
                else:
                    stats["incorrect"] += 1

    if pose_extractor is not None and stats["total_images"] and (
        stats["no_detection"] == stats["total_images"]
    ):
        raise RuntimeError(
            f"No keypoints were extracted from any of the {stats['total_images']} "
            "images, so the pose extractor is misconfigured. Nothing was written."
        )

    # Save COCO JSON
    coco_data = {
        "images": images_list,
        "annotations": annotations_list,
        "categories": categories,
    }
    coco_path = os.path.join(output_dir, "annotations.json")
    with open(coco_path, "w") as f:
        json.dump(coco_data, f)
    logger.info("COCO annotations saved: %s (%d images)", coco_path, len(images_list))

    # Save quality labels
    quality_path = os.path.join(output_dir, "quality_labels.json")
    with open(quality_path, "w") as f:
        json.dump(quality_labels, f)
    logger.info("Quality labels saved: %s", quality_path)

    logger.info("Stats: %s", stats)
    return stats


def merge_quality_labels_into_coco(output_dir: str) -> str:
    """
    Merge ``quality_labels.json`` into ``annotations.json``, producing
    ``annotations_with_quality.json`` with ``quality_score`` and
    ``exercise_id`` embedded directly in each annotation record.

    Why this exists
    ----------------
    ``convert_mendeley_yoga`` writes the real correct/incorrect labels to
    a *separate* file (``quality_labels.json``) instead of embedding them
    in the COCO annotations. Downstream,
    ``poseguard.training.train_gapqnet.load_gapqnet_data_from_path`` only
    ever reads ``annotations.json`` directly (a COCO-shaped file), and its
    label inference (``_infer_labels``) falls back to guessing quality
    from tokens like "wrong"/"incorrect" in the *file path* when no
    ``quality_score`` key is present in the record. Since the file path
    here is always something like ``.../annotations.json`` -- it never
    contains a per-image correctness token -- every single Mendeley
    sample was silently treated as unlabeled and skipped. In other words:
    the real ground-truth labels Mendeley provides were never actually
    reaching the model. This function bridges that gap by writing them
    into the annotation records themselves, where ``_infer_labels`` reads
    ``metadata.get("quality_score")`` directly.

    It also embeds ``exercise_id`` (the Mendeley ``asana_id``) per
    annotation, since ``_infer_labels``'s path-token fallback for exercise
    id only recognizes gym-exercise tokens ("squat", "push", "warmup")
    that never appear in yoga asana paths -- so without this, every
    Mendeley sample would collapse to the same default exercise_id=0 and
    lose per-asana conditioning entirely.

    Parameters
    ----------
    output_dir : str
        Directory containing ``annotations.json`` and
        ``quality_labels.json``, as produced by ``convert_mendeley_yoga``.

    Returns
    -------
    str
        Path to the merged ``annotations_with_quality.json`` file. Point
        ``load_gapqnet_data_from_path`` at this file (or a directory
        containing it) to actually use Mendeley's quality ground truth.
    """
    coco_path = os.path.join(output_dir, "annotations.json")
    quality_path = os.path.join(output_dir, "quality_labels.json")

    if not os.path.exists(coco_path):
        raise FileNotFoundError(f"Missing COCO annotations: {coco_path}")
    if not os.path.exists(quality_path):
        raise FileNotFoundError(f"Missing quality labels: {quality_path}")

    with open(coco_path, "r") as f:
        coco_data = json.load(f)
    with open(quality_path, "r") as f:
        quality_labels = json.load(f)

    quality_by_image: Dict[int, dict] = {
        entry["image_id"]: entry for entry in quality_labels
    }

    num_merged = 0
    num_missing = 0
    for ann in coco_data.get("annotations", []):
        quality_entry = quality_by_image.get(ann["image_id"])
        if quality_entry is None:
            num_missing += 1
            continue
        ann["quality_score"] = quality_entry["quality_score"]
        ann["exercise_id"] = quality_entry["asana_id"]
        num_merged += 1

    if num_missing:
        logger.warning(
            "%d annotation(s) had no matching quality label and were left "
            "unlabeled (will be skipped by _infer_labels).",
            num_missing,
        )

    merged_path = os.path.join(output_dir, "annotations_with_quality.json")
    with open(merged_path, "w") as f:
        json.dump(coco_data, f)
    logger.info(
        "Merged quality labels into %d/%d annotations -> %s",
        num_merged, num_merged + num_missing, merged_path,
    )
    return merged_path
