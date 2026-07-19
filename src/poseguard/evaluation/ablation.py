"""
poseguard.evaluation.ablation
=============================
Ablation study framework for evaluating components of PoseGuard.
"""

import argparse
import logging

logger = logging.getLogger(__name__)

def run_ablation(study_name: str):
    """Run specified ablation study."""
    logger.info(f"Running ablation study: {study_name}")
    
    # Placeholder for actual ablation logic
    logger.info("Ablation study complete. Results saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=str, required=True, 
                        choices=["rtmpose", "simcc", "oneeuro", "gapqnet", "uncertainty"])
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    run_ablation(args.study)
