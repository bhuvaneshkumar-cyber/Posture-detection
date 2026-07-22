"""
poseguard.datasets.coco_dataset
===============================
COCO dataset loader for pose estimation.
"""

from .base_dataset import PoseDataset
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

class CocoPoseDataset(PoseDataset):
    """Dataset for COCO 17-keypoint format."""
    def __init__(self, root: str, ann_file: str):
        super().__init__(root, ann_file)
        self._load_annotations()
        logger.info(f"Initialized CocoPoseDataset with {self.ann_file}")

    def _load_annotations(self) -> None:
        """Load valid person annotations and join them to image metadata."""
        with Path(self.ann_file).open("r", encoding="utf-8") as annotation_file:
            data = json.load(annotation_file)

        images = {image["id"]: image for image in data.get("images", [])}
        records = []
        for annotation in data.get("annotations", []):
            keypoints = annotation.get("keypoints", [])
            image = images.get(annotation.get("image_id"))
            if image is None or len(keypoints) != 51:
                continue
            if annotation.get("num_keypoints", 0) < 1:
                continue

            records.append({
                "image": str(Path(self.root) / image["file_name"]),
                "image_id": image["id"],
                "width": image.get("width"),
                "height": image.get("height"),
                "keypoints": np.asarray(keypoints, dtype=np.float32).reshape(17, 3),
                "bbox": np.asarray(annotation.get("bbox", []), dtype=np.float32),
                "category_id": annotation.get("category_id", 1),
            })
        self.data = records
