"""
poseguard.datasets.mendeley_dataset
===================================
Mendeley Yoga dataset loader.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .base_dataset import PoseDataset

logger = logging.getLogger(__name__)


class MendeleyYogaDataset(PoseDataset):
    """Dataset for Mendeley Yoga-style JSON annotations."""

    def __init__(self, root: str, ann_file: str):
        super().__init__(root, ann_file)
        self._load_annotations()

    def _load_annotations(self) -> None:
        path = Path(self.ann_file)
        if not path.exists():
            self.data = []
            return

        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        records: List[Dict[str, Any]] = []
        entries = payload.get("samples") if isinstance(payload, dict) else None
        if not isinstance(entries, list):
            entries = []

        for item in entries:
            if not isinstance(item, dict):
                continue
            keypoints = item.get("keypoints")
            if isinstance(keypoints, list):
                flat = np.asarray(keypoints, dtype=np.float32)
                if flat.size == 17 * 3:
                    keypoints_array = flat.reshape(17, 3)
                elif flat.size == 17 * 2:
                    keypoints_array = np.column_stack([flat.reshape(17, 2), np.ones(17, dtype=np.float32)])
                else:
                    continue
            else:
                continue

            records.append({
                "image": item.get("image", ""),
                "keypoints": keypoints_array,
                "label": item.get("label", "unknown"),
                "source": "mendeley",
            })

        self.data = records

    def __getitem__(self, idx):
        return self.data[idx]
