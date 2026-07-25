"""
poseguard.data_conversion.convert_fit3d
=======================================
Convert Fit3D (GHUM) annotations to the canonical COCO-17 "people" format
consumed by ``poseguard.datasets.fit3d_dataset.Fit3DDataset``.

Fixes applied (see bug-audit session)
--------------------------------------
1. This used to be a placeholder stub that wrote an empty COCO shell and
   never touched the input data at all. It now actually reads Fit3D
   annotation files and converts them.
2. Joint remapping now goes through the *semantic* mapping table
   ``skeleton_mapper.FIT3D_GHUM_TO_COCO_17`` (via
   ``convert_keypoints_to_coco17``), instead of naively truncating/
   reslicing the first 17 GHUM joints by position. Positional truncation
   silently produces anatomically wrong joints (e.g. treating a hip index
   as a shoulder) because GHUM joint order != COCO joint order.
3. This converter does NOT fabricate a quality/correctness label. Fit3D is
   a mocap exercise dataset with no posture-correctness annotations, so
   every output record is written WITHOUT a "quality_score" key. Anything
   downstream (e.g. GA-PQNet training) must treat missing quality_score as
   "unlabeled" and either skip the sample for the quality-regression loss
   or use it for an unsupervised/pretraining objective only. Do not default
   this to 1.0 -- see train_gapqnet.py's _infer_labels for the paired fix.
4. category_id is a fixed literal (1 == "person"), never derived from any
   per-frame index, so there's no risk of it drifting/overflowing when
   iterating many subjects/actions/frames.

Expected raw layout
--------------------
This targets the common Fit3D export layout:

    <fit3d_dir>/<subject>/<modality>/<action>.json

where <modality> is one of:
  - "joints3d_25"  : 3D GHUM keypoints, shape (num_frames, 25, 3)
  - "joints2d"      : 2D GHUM keypoints, shape (num_frames, 25, 2)  (or the
                       alternate key name "j2d")

Each JSON file may either be a bare list of frames, or a dict with the
frames under one of the keys above (mirroring what
``poseguard.training.train_gapqnet.load_gapqnet_data_from_path`` already
expects when reading Fit3D-shaped JSON directly).

If your local Fit3D export uses different key names or directory layout,
adjust ``_iter_annotation_files`` / ``_load_frames`` accordingly -- the
important part to preserve is that indices from the GHUM skeleton go
through ``FIT3D_GHUM_TO_COCO_17`` and quality is never fabricated.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from .skeleton_mapper import convert_keypoints_to_coco17

logger = logging.getLogger(__name__)

# Fit3D 2D exports are typically normalized to a fixed render resolution.
# If your export stores real image dimensions elsewhere, wire them through
# instead of this fallback.
DEFAULT_IMG_SIZE = (900, 900)  # (width, height)


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _extract_frames(payload) -> Tuple[Optional[List], bool]:
    """
    Pull a list of per-frame joint arrays out of a Fit3D JSON payload.

    Returns
    -------
    (frames, is_3d)
        frames: list of (25, 2|3) arrays, or None if nothing usable found.
        is_3d: whether the frames are 3D (x, y, z) or 2D (x, y).
    """
    if isinstance(payload, dict):
        if "joints3d_25" in payload:
            return payload["joints3d_25"], True
        for key in ("joints2d", "j2d", "joints_2d"):
            if key in payload:
                return payload[key], False
        return None, False
    if isinstance(payload, list):
        return payload, False
    return None, False


def _iter_annotation_files(fit3d_dir: str):
    """Yield every .json annotation file under the Fit3D root."""
    root = Path(fit3d_dir)
    for path in sorted(root.rglob("*.json")):
        yield path


def convert_fit3d_to_coco(
    fit3d_dir: str,
    output_dir: str,
    img_width: int = DEFAULT_IMG_SIZE[0],
    img_height: int = DEFAULT_IMG_SIZE[1],
) -> Dict[str, int]:
    """
    Convert Fit3D GHUM annotations to per-frame COCO-17 "people" JSON files.

    Each input annotation file (one subject/action) produces one output
    JSON file with the same relative path, containing:

        {"people": [{"image": ..., "keypoints": [x1,y1,v1, ...], "bbox": [...]}]}

    one entry per frame. No quality_score is written -- see module docstring.
    """
    os.makedirs(output_dir, exist_ok=True)
    fit3d_root = Path(fit3d_dir)
    out_root = Path(output_dir)

    stats = {"files_processed": 0, "frames_converted": 0, "frames_skipped": 0}

    for ann_path in tqdm(list(_iter_annotation_files(fit3d_dir)), desc="Converting Fit3D"):
        try:
            payload = _load_json(ann_path)
        except Exception as e:
            logger.warning("Failed to parse %s: %s", ann_path, e)
            continue

        frames, is_3d = _extract_frames(payload)
        if not frames:
            continue

        people_records = []
        for frame_idx, frame in enumerate(frames):
            joints = np.asarray(frame, dtype=np.float32)
            if joints.ndim != 2 or joints.shape[0] < 2:
                stats["frames_skipped"] += 1
                continue

            # Semantic GHUM -> COCO-17 mapping (NOT positional truncation).
            if is_3d:
                # Drop depth for the 2D "people" format; keep only (x, y).
                joints_xy = joints[:, :2]
            else:
                joints_xy = joints

            coco_kps = convert_keypoints_to_coco17(
                joints_xy, source_format="fit3d_ghum", fill_missing="interpolate"
            )  # (17, 2)

            # Visibility: mark mapped joints as visible(2), unmapped
            # (all-zero, i.e. not produced by the mapping) as absent(0).
            visibility = np.where(
                np.any(coco_kps != 0.0, axis=1), 2, 0
            ).astype(np.float32)

            keypoints_flat: List[float] = []
            visible_pts = []
            for (x, y), v in zip(coco_kps, visibility):
                keypoints_flat.extend([float(x), float(y), float(v)])
                if v > 0:
                    visible_pts.append((x, y))

            if not visible_pts:
                stats["frames_skipped"] += 1
                continue

            xs = [p[0] for p in visible_pts]
            ys = [p[1] for p in visible_pts]
            pad = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.1
            bbox = [
                float(max(0.0, min(xs) - pad)),
                float(max(0.0, min(ys) - pad)),
                float(min(img_width, max(xs) - min(xs) + 2 * pad)),
                float(min(img_height, max(ys) - min(ys) + 2 * pad)),
            ]

            people_records.append({
                "image": f"{ann_path.stem}_frame{frame_idx:06d}",
                "keypoints": keypoints_flat,
                "bbox": bbox,
                "category_id": 1,  # fixed literal -- see module docstring
                # Deliberately no "quality_score" key: Fit3D carries no
                # posture-correctness ground truth. Do not fabricate one.
            })
            stats["frames_converted"] += 1

        if not people_records:
            continue

        rel_path = ann_path.relative_to(fit3d_root)
        out_path = out_root / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump({"people": people_records}, f)

        stats["files_processed"] += 1

    logger.info(
        "Fit3D conversion complete: %d files, %d frames converted, %d frames skipped",
        stats["files_processed"], stats["frames_converted"], stats["frames_skipped"],
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit3d_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--img_width", type=int, default=DEFAULT_IMG_SIZE[0])
    parser.add_argument("--img_height", type=int, default=DEFAULT_IMG_SIZE[1])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    convert_fit3d_to_coco(args.fit3d_dir, args.output_dir, args.img_width, args.img_height)
