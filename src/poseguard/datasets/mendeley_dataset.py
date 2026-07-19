"""
poseguard.datasets.mendeley_dataset
===================================
Mendeley Yoga dataset loader.
"""

from .base_dataset import PoseDataset
import logging

logger = logging.getLogger(__name__)

class MendeleyYogaDataset(PoseDataset):
    """Dataset for Mendeley Yoga."""
    def __init__(self, root: str, ann_file: str):
        super().__init__(root, ann_file)
        logger.info(f"Initialized MendeleyYogaDataset with {self.ann_file}")
        
    def __getitem__(self, idx):
        return super().__getitem__(idx)
