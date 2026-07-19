"""
poseguard.datasets.coco_dataset
===============================
COCO dataset loader for pose estimation.
"""

from .base_dataset import PoseDataset
import logging

logger = logging.getLogger(__name__)

class CocoPoseDataset(PoseDataset):
    """Dataset for COCO 17-keypoint format."""
    def __init__(self, root: str, ann_file: str):
        super().__init__(root, ann_file)
        logger.info(f"Initialized CocoPoseDataset with {self.ann_file}")
        
    def __getitem__(self, idx):
        # Implementation details for COCO loading
        return super().__getitem__(idx)
