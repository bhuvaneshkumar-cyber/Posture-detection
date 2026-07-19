"""
PoseGuard — Real-Time Posture Monitoring and Correction Framework.

Modules
-------
models      : Detection, pose estimation, GA-PQNet, exercise recognition.
biomechanics: Joint angles, bone vectors, symmetry, alignment, CoM.
datasets    : COCO, Fit3D, Mendeley Yoga, Human3.6M loaders.
data_conversion : Format converters between dataset schemas.
feedback    : Explainable corrective-feedback engine.
training    : Training loops for every sub-model.
evaluation  : Metrics (mAP, PCK, MPJPE, angle error, F1, ROC-AUC).
deployment  : ONNX / TensorRT / TorchScript export and benchmarking.
utils       : Config, logging, checkpointing, visualization helpers.
"""

__version__ = "1.0.0"
__author__ = "Bhuvanesh Kumar R"
