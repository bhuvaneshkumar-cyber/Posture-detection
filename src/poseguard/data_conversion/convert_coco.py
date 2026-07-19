"""
poseguard.data_conversion.convert_coco
======================================
Convert COCO keypoint annotations to Ultralytics YOLO Pose format.

COCO JSON Format:
  annotations[i] = {
    "image_id": int,
    "keypoints": [x1,y1,v1, x2,y2,v2, ...],  # 17*3 = 51 values
    "bbox": [x, y, w, h],
    "num_keypoints": int,
    ...
  }

Ultralytics Pose Format (per image .txt):
  <class_id> <cx> <cy> <w> <h> <x1> <y1> <v1> ... <x17> <y17> <v17>
  All coordinates normalised to [0, 1].
"""

from __future__ import annotations

import json
import os
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


def convert_coco_to_ultralytics(
    coco_ann_path: str,
    output_dir: str,
    img_dir: Optional[str] = None,
    create_symlinks: bool = False,
) -> Dict[str, int]:
    """
    Convert COCO keypoint annotations to Ultralytics YOLO Pose format.

    Parameters
    ----------
    coco_ann_path : str
        Path to COCO annotation JSON (e.g. person_keypoints_train2017.json).
    output_dir : str
        Output directory.  Creates ``labels/`` (and optionally ``images/``).
    img_dir : str, optional
        Source image directory for creating symlinks.
    create_symlinks : bool
        If True, create symlinks in ``output_dir/images/`` pointing
        to the source images.

    Returns
    -------
    dict
        Statistics: num_images, num_annotations, num_skipped.
    """
    logger.info("Loading COCO annotations: %s", coco_ann_path)

    with open(coco_ann_path, "r") as f:
        coco = json.load(f)

    # Build image lookup
    images: Dict[int, dict] = {img["id"]: img for img in coco["images"]}

    # Group annotations by image
    img_to_anns: Dict[int, List[dict]] = {}
    for ann in coco.get("annotations", []):
        img_id = ann["image_id"]
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)

    # Create output directories
    labels_dir = os.path.join(output_dir, "labels")
    os.makedirs(labels_dir, exist_ok=True)

    if create_symlinks and img_dir:
        out_img_dir = os.path.join(output_dir, "images")
        os.makedirs(out_img_dir, exist_ok=True)

    stats = {"num_images": 0, "num_annotations": 0, "num_skipped": 0}

    for img_id, img_info in tqdm(images.items(), desc="Converting COCO"):
        img_w = img_info["width"]
        img_h = img_info["height"]
        file_name = img_info["file_name"]
        base_name = Path(file_name).stem

        anns = img_to_anns.get(img_id, [])
        if not anns:
            continue

        lines: List[str] = []
        for ann in anns:
            # Skip crowd annotations or those without keypoints
            if ann.get("iscrowd", 0):
                stats["num_skipped"] += 1
                continue
            if ann.get("num_keypoints", 0) == 0:
                stats["num_skipped"] += 1
                continue

            # Parse bounding box (COCO: [x, y, w, h])
            bx, by, bw, bh = ann["bbox"]
            # Convert to centre-normalised format
            cx = (bx + bw / 2.0) / img_w
            cy = (by + bh / 2.0) / img_h
            nw = bw / img_w
            nh = bh / img_h

            # Parse keypoints
            kps_flat = ann["keypoints"]  # [x1,y1,v1, x2,y2,v2, ...]
            assert len(kps_flat) == 51, f"Expected 51 values, got {len(kps_flat)}"

            kp_str_parts = []
            for k in range(17):
                kx = kps_flat[k * 3] / img_w
                ky = kps_flat[k * 3 + 1] / img_h
                kv = kps_flat[k * 3 + 2]  # 0=not labeled, 1=labeled not visible, 2=visible
                kp_str_parts.append(f"{kx:.6f} {ky:.6f} {kv}")

            kp_str = " ".join(kp_str_parts)
            line = f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f} {kp_str}"
            lines.append(line)
            stats["num_annotations"] += 1

        if lines:
            label_path = os.path.join(labels_dir, f"{base_name}.txt")
            with open(label_path, "w") as f:
                f.write("\n".join(lines))
            stats["num_images"] += 1

            # Create image symlink
            if create_symlinks and img_dir:
                src = os.path.join(img_dir, file_name)
                dst = os.path.join(out_img_dir, file_name)
                if os.path.exists(src) and not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    try:
                        os.symlink(src, dst)
                    except OSError:
                        import shutil
                        shutil.copy2(src, dst)

    logger.info(
        "COCO conversion complete: %d images, %d annotations, %d skipped",
        stats["num_images"], stats["num_annotations"], stats["num_skipped"],
    )
    return stats


def create_coco_yaml(
    output_path: str,
    train_img_dir: str,
    val_img_dir: str,
    num_keypoints: int = 17,
    keypoint_names: Optional[List[str]] = None,
    skeleton: Optional[List[List[int]]] = None,
) -> str:
    """
    Create a YAML dataset config for Ultralytics YOLO Pose training.

    Returns
    -------
    str
        Path to the created YAML file.
    """
    from .skeleton_mapper import (
        COCO_KEYPOINT_NAMES,
        COCO_SKELETON_EDGES,
    )

    if keypoint_names is None:
        keypoint_names = COCO_KEYPOINT_NAMES
    if skeleton is None:
        skeleton = [list(edge) for edge in COCO_SKELETON_EDGES]

    content = f"""# PoseGuard COCO Pose Dataset Config
# Auto-generated by poseguard.data_conversion.convert_coco

path: .
train: {train_img_dir}
val: {val_img_dir}

kpt_shape: [{num_keypoints}, 3]

names:
  0: person

# Skeleton connectivity (for visualization)
skeleton:
"""
    for edge in skeleton:
        content += f"  - [{edge[0]}, {edge[1]}]\n"

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write(content)

    logger.info("Dataset YAML created: %s", output_path)
    return output_path
