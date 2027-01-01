"""
PoseGuard: Real-Time Posture Monitoring and Correction
for Yoga and Fitness Activities.

Publication-quality research framework featuring GA-PQNet
(Graph-Attention Posture Quality Network).
"""

from pathlib import Path
from setuptools import setup, find_packages

README_PATH = Path(__file__).resolve().parent / "README.md"
long_description = ""
if README_PATH.exists():
    with open(README_PATH, encoding="utf-8") as f:
        long_description = f.read()

setup(
    name="poseguard",
    version="1.0.0",
    description=(
        "Real-Time Posture Monitoring and Correction for Yoga "
        "and Fitness Activities with Explainable AI"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Bhuvanesh Kumar R",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        # Core
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "numpy>=1.24.0",
        "opencv-python>=4.9.0",
        "pyyaml>=6.0.1",
        "tqdm>=4.66.0",
        "ultralytics>=8.2.0",
        # Scientific / data
        "scikit-learn>=1.3.0",
        # Logging
        "tensorboard>=2.15.0",
        "rich>=13.7.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0"],
        "deploy": ["onnx>=1.15.0", "onnxruntime>=1.17.0", "onnxscript>=0.1.0"],
        # Optional research backend. Needs compiled CUDA ops -- install in a
        # dedicated environment, not alongside the default ONNX path.
        "mmpose": [
            "openmim>=0.3.9",
            "mmengine>=0.10.0",
            "mmcv>=2.1.0,<2.2.0",
            "mmdet>=3.3.0,<3.4.0",
            "mmpose>=1.3.0,<1.4.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.10",
    ],
)
