"""
PoseGuard — Real-Time Posture Monitoring and Correction Framework.

Modules
-------
models      : Detection, pose estimation, GA-PQNet.
biomechanics: Joint angles, bone vectors, symmetry, alignment, CoM.
datasets    : COCO and Fit3D loaders.
data_conversion : Format converters between dataset schemas.
feedback    : Explainable corrective-feedback engine.
training    : GA-PQNet training loop.
evaluation  : Metrics (mAP, PCK, MPJPE, angle error, F1, ROC-AUC).
deployment  : ONNX export and latency benchmark.
utils       : Config, logging, checkpointing, visualization helpers.
"""

__version__ = "1.0.0"
__author__ = "Bhuvanesh Kumar R"
