"""
poseguard.datasets.fit3d_dataset
================================
Fit3D dataset loader for pose estimation and exercise recognition.
"""

from .base_dataset import PoseDataset
import logging

logger = logging.getLogger(__name__)

class Fit3DDataset(PoseDataset):
    """Dataset for Fit3D GHUM format."""
    def __init__(self, root: str, ann_file: str):
        super().__init__(root, ann_file)
        logger.info(f"Initialized Fit3DDataset with {self.ann_file}")
        
    def __getitem__(self, idx):
        return super().__getitem__(idx)
