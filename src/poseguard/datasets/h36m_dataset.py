"""
poseguard.datasets.h36m_dataset
===============================
Human3.6M dataset loader.
"""

from .base_dataset import PoseDataset
import logging

logger = logging.getLogger(__name__)

class Human36MDataset(PoseDataset):
    """Dataset for Human3.6M."""
    def __init__(self, root: str, ann_file: str):
        super().__init__(root, ann_file)
        logger.info(f"Initialized Human36MDataset with {self.ann_file}")
        
    def __getitem__(self, idx):
        return super().__getitem__(idx)
