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
    raise NotImplementedError(
        f"Module run_ablation is a placeholder. Ablation study '{study_name}' "
        f"has not been implemented yet. See implementation_plan.md Section 12.2 "
        f"for the planned ablation studies."
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=str, required=True, 
                        choices=["rtmpose", "simcc", "oneeuro", "gapqnet", "uncertainty"])
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    run_ablation(args.study)
