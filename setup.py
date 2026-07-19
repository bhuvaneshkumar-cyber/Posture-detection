"""
PoseGuard: Real-Time Posture Monitoring and Correction
for Yoga and Fitness Activities.

Publication-quality research framework featuring GA-PQNet
(Graph-Attention Posture Quality Network).
"""

from setuptools import setup, find_packages

setup(
    name="poseguard",
    version="1.0.0",
    description=(
        "Real-Time Posture Monitoring and Correction for Yoga "
        "and Fitness Activities with Explainable AI"
    ),
    author="Bhuvanesh Kumar R",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "numpy>=1.24.0",
        "opencv-python>=4.9.0",
        "scipy>=1.11.0",
        "pyyaml>=6.0.1",
        "tqdm>=4.66.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0"],
        "deploy": ["onnx>=1.15.0", "onnxruntime-gpu>=1.17.0"],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.10",
    ],
)
