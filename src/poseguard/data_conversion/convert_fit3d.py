"""
poseguard.data_conversion.convert_fit3d
=======================================
Convert Fit3D dataset to COCO-17 canonical format.
"""

import argparse
import json
import os
from pathlib import Path
import logging

import numpy as np

logger = logging.getLogger(__name__)

def convert_fit3d_to_coco(fit3d_dir: str, output_dir: str):
    """
    Convert Fit3D GHUM skeleton data to COCO format.
    """
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Converting Fit3D from {fit3d_dir} to {output_dir}")
    
    # Placeholder for actual conversion logic
    # Fit3D uses GHUM format. We map the corresponding joints to COCO-17.
    
    output_data = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "person", "keypoints": []}]
    }
    
    output_path = os.path.join(output_dir, "fit3d_coco_format.json")
    with open(output_path, "w") as f:
        json.dump(output_data, f)
        
    logger.info(f"Saved converted Fit3D annotations to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit3d_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    convert_fit3d_to_coco(args.fit3d_dir, args.output_dir)
