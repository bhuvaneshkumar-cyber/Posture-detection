"""
poseguard.utils.config
======================
Hierarchical configuration management.

Design Philosophy
-----------------
We use a dataclass-based config with YAML override support.  This provides:
  1. Type safety via dataclass annotations.
  2. Reproducibility via deterministic serialisation.
  3. CLI/YAML override via OmegaConf merge.
"""

from __future__ import annotations

import os
import yaml
import copy
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


# ── Model Configurations ────────────────────────────────────────────

@dataclass
class DetectorConfig:
    """YOLO11-m person detection configuration."""
    model_name: str = "yolo11m.pt"
    conf_threshold: float = 0.5
    iou_threshold: float = 0.45
    img_size: int = 640
    device: str = "cuda:0"
    half: bool = True  # FP16 inference


@dataclass
class PoseEstimatorConfig:
    """RTMPose-m configuration."""
    model_name: str = "rtmpose-m"
    backbone: str = "CSPNeXt-m"
    codec: str = "SimCC"
    input_size: List[int] = field(default_factory=lambda: [256, 192])
    simcc_split_ratio: float = 2.0
    sigma: float = 5.66
    num_keypoints: int = 17
    device: str = "cuda:0"
    half: bool = True
    # Pretrained checkpoint (MMPose model-zoo)
    checkpoint: str = ""


@dataclass
class TemporalFilterConfig:
    """OneEuro filter parameters."""
    enabled: bool = True
    min_cutoff: float = 1.0
    beta: float = 0.007
    d_cutoff: float = 1.0





@dataclass
class GAPQNetConfig:
    """GA-PQNet (Graph-Attention Posture Quality Network) config."""
    num_keypoints: int = 17
    node_feature_dim: int = 7  # x, y, conf, angle_feat, bone_feat, neck, spine
    hidden_dim: int = 128
    num_heads: int = 4
    num_gat_layers: int = 2
    num_exercises: int = 10
    exercise_embed_dim: int = 32
    dropout: float = 0.2
    mc_dropout_samples: int = 10  # Epistemic uncertainty
    checkpoint: str = ""


# ── Training Configurations ─────────────────────────────────────────

@dataclass
class OptimizerConfig:
    name: str = "AdamW"
    lr: float = 5e-4
    weight_decay: float = 0.05
    betas: List[float] = field(default_factory=lambda: [0.9, 0.999])


@dataclass
class SchedulerConfig:
    name: str = "CosineAnnealingLR"
    T_max: int = 210
    eta_min: float = 1e-6
    warmup_epochs: int = 5
    warmup_lr: float = 1e-6


@dataclass
class TrainingConfig:
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    epochs: int = 210
    batch_size: int = 64
    gradient_accumulation_steps: int = 2
    mixed_precision: bool = True
    ema_decay: float = 0.9998
    early_stopping_patience: int = 20
    seed: int = 42
    num_workers: int = 4
    pin_memory: bool = True
    save_interval: int = 10
    eval_interval: int = 5
    log_interval: int = 50


# ── Dataset Configurations ──────────────────────────────────────────

@dataclass
class DatasetConfig:
    name: str = "coco"
    root: str = ""

    num_keypoints: int = 17
    skeleton_type: str = "coco17"


# ── Deployment Configurations ───────────────────────────────────────

@dataclass
class DeploymentConfig:
    format: str = "onnx"  # onnx | tensorrt | torchscript
    fp16: bool = True
    dynamic_batch: bool = False
    # LayerNorm is only natively exported from opset 17 (the dynamo ONNX
    # exporter emits LayerNormalization, which has no opset-13 equivalent),
    # so 13 would be silently bumped to 18 -- keep the config in sync.
    opset_version: int = 18
    trt_workspace_gb: int = 4


# ── Master Configuration ────────────────────────────────────────────

@dataclass
class PoseGuardConfig:
    """Top-level configuration aggregating all sub-configs."""
    project_name: str = "PoseGuard"
    experiment_name: str = "exp001"
    output_dir: str = "outputs"
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    pose_estimator: PoseEstimatorConfig = field(default_factory=PoseEstimatorConfig)
    temporal_filter: TemporalFilterConfig = field(default_factory=TemporalFilterConfig)
    gapqnet: GAPQNetConfig = field(default_factory=GAPQNetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    deployment: DeploymentConfig = field(default_factory=DeploymentConfig)


# ── Helper Functions ────────────────────────────────────────────────

def load_config(yaml_path: Optional[str] = None) -> PoseGuardConfig:
    """
    Load configuration from a YAML file, merging with defaults.

    Parameters
    ----------
    yaml_path : str or None
        Path to a YAML override file.  If None, returns defaults.

    Returns
    -------
    PoseGuardConfig
        Fully resolved configuration object.
    """
    cfg = PoseGuardConfig()

    if yaml_path is not None and os.path.isfile(yaml_path):
        with open(yaml_path, "r") as f:
            overrides: Dict[str, Any] = yaml.safe_load(f) or {}
        cfg = _merge_overrides(cfg, overrides)

    # Ensure output directory exists
    exp_dir = os.path.join(cfg.output_dir, cfg.experiment_name)
    os.makedirs(exp_dir, exist_ok=True)

    return cfg


def save_config(cfg: PoseGuardConfig, path: str) -> None:
    """Serialise config to YAML for reproducibility."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(asdict(cfg), f, default_flow_style=False, sort_keys=False)


def _merge_overrides(cfg: PoseGuardConfig, overrides: Dict[str, Any]) -> PoseGuardConfig:
    """Recursively merge YAML overrides into a dataclass config."""
    cfg_dict = asdict(cfg)
    _deep_update(cfg_dict, overrides)
    return _dict_to_config(cfg_dict)


def _deep_update(base: dict, updates: dict) -> dict:
    """In-place deep-merge *updates* into *base*."""
    for key, val in updates.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_update(base[key], val)
        else:
            base[key] = val
    return base


def _dict_to_config(d: Dict[str, Any]) -> PoseGuardConfig:
    """Reconstruct a PoseGuardConfig from a plain dict."""
    return PoseGuardConfig(
        project_name=d.get("project_name", "PoseGuard"),
        experiment_name=d.get("experiment_name", "exp001"),
        output_dir=d.get("output_dir", "outputs"),
        detector=DetectorConfig(**d.get("detector", {})),
        pose_estimator=PoseEstimatorConfig(**d.get("pose_estimator", {})),
        temporal_filter=TemporalFilterConfig(**d.get("temporal_filter", {})),
        gapqnet=GAPQNetConfig(**d.get("gapqnet", {})),
        training=TrainingConfig(
            optimizer=OptimizerConfig(**d.get("training", {}).get("optimizer", {})),
            scheduler=SchedulerConfig(**d.get("training", {}).get("scheduler", {})),
            **{
                k: v
                for k, v in d.get("training", {}).items()
                if k not in ("optimizer", "scheduler")
            },
        ),
        dataset=DatasetConfig(**d.get("dataset", {})),
        deployment=DeploymentConfig(**d.get("deployment", {})),
    )
