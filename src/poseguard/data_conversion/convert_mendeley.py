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
        Root directory of the extracted Mendeley dataset.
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
    stats = {"total_images": 0, "correct": 0, "incorrect": 0, "no_detection": 0}

    # Traverse dataset structure
    root = Path(dataset_root)
    for asana_name in YOGA_ASANAS:
        asana_dir = root / asana_name
        if not asana_dir.exists():
            # Try alternative naming
            for d in root.iterdir():
                if asana_name.lower() in d.name.lower():
                    asana_dir = d
                    break

        if not asana_dir.exists():
            logger.warning("Asana directory not found: %s", asana_name)
            continue

        # Process Right Steps and Wrong Steps
        for quality_label in ["Right Steps", "Wrong Steps", "Right_Steps", "Wrong_Steps",
                              "right_steps", "wrong_steps", "Right", "Wrong"]:
            quality_dir = asana_dir / quality_label
            if not quality_dir.exists():
                continue

            is_correct = "right" in quality_label.lower()

            # Find all images recursively
            image_files = []
            for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
                image_files.extend(quality_dir.rglob(ext))

            for img_path in tqdm(
                sorted(image_files),
                desc=f"{asana_name}/{quality_label}",
                leave=False,
            ):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                h, w = img.shape[:2]
                img_id += 1
                stats["total_images"] += 1

                # Image record
                rel_path = img_path.relative_to(root)
                images_list.append({
                    "id": img_id,
                    "file_name": str(rel_path),
                    "width": w,
                    "height": h,
                })

                # Extract keypoints
                keypoints_flat = [0] * 51  # Default: no keypoints
                num_kps = 0
                bbox = [0, 0, w, h]

                if extract_keypoints and pose_extractor is not None:
                    try:
                        kps = pose_extractor(img)  # (17, 3)
                        if kps is not None and kps.shape == (17, 3):
                            keypoints_flat = []
                            num_kps = 0
                            for k in range(17):
                                x, y, v = float(kps[k, 0]), float(kps[k, 1]), int(kps[k, 2] > 0.3) + 1
                                if kps[k, 2] < 0.1:
                                    v = 0
                                keypoints_flat.extend([x, y, v])
                                if v > 0:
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
                    except Exception as e:
                        logger.debug("Keypoint extraction failed for %s: %s", img_path, e)
                        stats["no_detection"] += 1
                        continue

                if num_kps == 0 and extract_keypoints:
                    stats["no_detection"] += 1

                ann_id += 1
                annotations_list.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "keypoints": keypoints_flat,
                    "num_keypoints": num_kps,
                    "bbox": bbox,
                    "area": bbox[2] * bbox[3],
                    "iscrowd": 0,
                })

                # Quality label
                quality_labels.append({
                    "image_id": img_id,
                    "asana": asana_name,
                    "asana_id": ASANA_TO_ID[asana_name],
                    "is_correct": is_correct,
                    "quality_score": 1.0 if is_correct else 0.0,
                })

                if is_correct:
                    stats["correct"] += 1
                else:
                    stats["incorrect"] += 1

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
