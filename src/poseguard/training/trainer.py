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
        logger.info("Starting training loop...")
        
    def validate(self):
        logger.info("Starting validation loop...")
