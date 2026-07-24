"""
poseguard.training.train_pose
=============================
Training script for pose estimation model (RTMPose).
"""

import argparse
import logging
from .trainer import BaseTrainer

logger = logging.getLogger(__name__)

class PoseTrainer(BaseTrainer):
    """Trainer for RTMPose."""
    def train(self):
        raise NotImplementedError(
            "Module PoseTrainer is a placeholder. RTMPose uses pretrained weights "
            "from the MMPose model zoo. Fine-tuning should be done via MMPose's "
            "native training scripts, not this stub."
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    trainer = PoseTrainer(args.config)
    trainer.train()
