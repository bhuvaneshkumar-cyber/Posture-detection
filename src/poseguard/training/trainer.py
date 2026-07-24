"""
poseguard.training.trainer
==========================
Base trainer class.
"""

import logging

logger = logging.getLogger(__name__)

class BaseTrainer:
    """Base trainer handling common training loops."""
    def __init__(self, config):
        self.config = config
        
    def train(self):
        raise NotImplementedError(
            "Module BaseTrainer is a placeholder. The real training loop is in "
            "poseguard.training.train_gapqnet.train_gapqnet()."
        )

    def validate(self):
        raise NotImplementedError(
            "Module BaseTrainer is a placeholder. The real validation loop is in "
            "poseguard.training.train_gapqnet._validate_gapqnet()."
        )
