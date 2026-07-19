"""
poseguard.datasets.base_dataset
===============================
Base dataset classes for PoseGuard.
"""

from torch.utils.data import Dataset
import numpy as np

class PoseDataset(Dataset):
    """Base class for pose estimation datasets."""
    def __init__(self, root: str, ann_file: str):
        self.root = root
        self.ann_file = ann_file
        self.data = []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
