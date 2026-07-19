"""
poseguard.training.train_gapqnet
================================
Training loop for GA-PQNet (Graph-Attention Posture Quality Network).

Supports:
  - Mixed-precision training (AMP)
  - EMA (Exponential Moving Average)
  - Gradient accumulation
  - Learning rate warmup + cosine annealing
  - Early stopping
  - TensorBoard logging
  - Checkpoint save/resume
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..models.gapqnet import GAPQNet, GAPQNetLoss
from ..utils.checkpoint import ModelEMA, save_checkpoint, load_checkpoint, EarlyStopping
from ..utils.logger import PoseGuardLogger
from ..utils.config import TrainingConfig, GAPQNetConfig

logger = logging.getLogger(__name__)


import json
from pathlib import Path
from poseguard.biomechanics.feature_extractor import BiomechanicalFeatureExtractor
from poseguard.models.gapqnet import build_node_features

class PostureQualityDataset(Dataset):
    """
    Dataset for GA-PQNet training.

    Each sample contains:
      - node_features: (17, F) — per-joint features
      - adjacency: (17, 17) — skeleton adjacency (shared)
      - exercise_id: int — exercise class
      - quality_score: float — ground truth quality ∈ [0, 1]

    Data can come from:
      - Fit3D: trainer (quality=1.0) vs trainee (quality estimated)
      - Mendeley Yoga: correct (1.0) vs incorrect (0.0)
    """

    def __init__(
        self,
        node_features: np.ndarray,   # (N, 17, F)
        exercise_ids: np.ndarray,     # (N,)
        quality_scores: np.ndarray,   # (N,)
        adjacency: np.ndarray,        # (17, 17)
    ) -> None:
        self.node_features = torch.from_numpy(node_features).float()
        self.exercise_ids = torch.from_numpy(exercise_ids).long()
        self.quality_scores = torch.from_numpy(quality_scores).float().unsqueeze(-1)
        self.adjacency = torch.from_numpy(adjacency).float()

    def __len__(self) -> int:
        return self.node_features.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "node_features": self.node_features[idx],
            "exercise_id": self.exercise_ids[idx],
            "quality_score": self.quality_scores[idx],
        }

def load_gapqnet_data_from_path(path: str, adjacency: np.ndarray) -> PostureQualityDataset:
    """Load COCO annotations into a PostureQualityDataset by navigating directories or reading a file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path not found: {path}")
        
    json_files = []
    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            for file in files:
                if file.endswith('.json'):
                    json_files.append(os.path.join(root, file))
    else:
        json_files = [path]
        
    if not json_files:
        raise FileNotFoundError(f"No .json annotation files found in {path}")
        
    node_features_list = []
    exercise_ids_list = []
    quality_scores_list = []
    
    extractor = BiomechanicalFeatureExtractor()
    
    for ann_path in json_files:
        with open(ann_path, "r") as f:
            try:
                data = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to parse {ann_path}: {e}")
                continue
            
        # 1. COCO Format
        if isinstance(data, dict) and "annotations" in data and "images" in data:
            img_lookup = {img["id"]: img for img in data.get("images", [])}
            for ann in data.get("annotations", []):
                if ann.get("num_keypoints", 0) < 1: continue
                img_info = img_lookup.get(ann["image_id"])
                if not img_info: continue
                
                img_w, img_h = img_info["width"], img_info["height"]
                kps_flat = ann.get("keypoints", [])
                if len(kps_flat) != 51: continue
                
                kps = np.array(kps_flat).reshape(17, 3)
                biomech_feats = extractor.extract(kps, img_w, img_h)
                node_feats = build_node_features(kps, biomech_feats)
                
                node_features_list.append(node_feats)
                exercise_ids_list.append(ann.get("category_id", 0))
                quality_scores_list.append(ann.get("quality_score", 1.0))
                
        # 2. Generic / Fit3D / Mendeley Formats
        else:
            frames = []
            if isinstance(data, dict):
                # Check known keys
                if "joints3d_25" in data:
                    frames = data["joints3d_25"]
                elif "joints" in data:
                    frames = data["joints"]
                else:
                    # Iterate through dict values looking for arrays
                    for k, v in data.items():
                        if isinstance(v, list) and len(v) > 0:
                            if isinstance(v[0], (int, float)):
                                frames.append(v)
                            elif isinstance(v[0], list):
                                frames.extend(v)
            elif isinstance(data, list):
                if len(data) > 0:
                    if isinstance(data[0], list):
                        frames = data
                    elif isinstance(data[0], (int, float)):
                        frames = [data]
            
            if not frames:
                continue
                
            for frame in frames:
                frame_arr = np.array(frame)
                
                # Reshape to (N, 3) or (N, 2)
                if frame_arr.size % 3 == 0:
                    kps = frame_arr.reshape(-1, 3)
                elif frame_arr.size % 2 == 0:
                    # Add dummy confidence if only x,y are given
                    kps_2d = frame_arr.reshape(-1, 2)
                    kps = np.concatenate([kps_2d, np.ones((kps_2d.shape[0], 1))], axis=1)
                else:
                    continue
                    
                # We need exactly 17 joints for GAPQNet (or at least truncate/pad)
                if kps.shape[0] >= 17:
                    kps = kps[:17, :]
                else:
                    continue
                    
                # Generic image bounds for normalized 3D/2D data
                img_w, img_h = 1000, 1000
                biomech_feats = extractor.extract(kps, img_w, img_h)
                node_feats = build_node_features(kps, biomech_feats)
                
                # Derive simple labels from filename
                ex_id = 0
                path_lower = ann_path.lower()
                if "squat" in path_lower: ex_id = 1
                elif "push" in path_lower: ex_id = 2
                elif "warmup" in path_lower: ex_id = 3
                
                quality = 1.0
                if "incorrect" in path_lower or "bad" in path_lower:
                    quality = 0.0
                    
                node_features_list.append(node_feats)
                exercise_ids_list.append(ex_id)
                quality_scores_list.append(quality)
                
    if not node_features_list:
        raise ValueError(f"No valid annotations found in {path}")
        
    return PostureQualityDataset(
        node_features=np.stack(node_features_list).astype(np.float32),
        exercise_ids=np.array(exercise_ids_list, dtype=np.int64),
        quality_scores=np.array(quality_scores_list, dtype=np.float32),
        adjacency=adjacency
    )


def train_gapqnet(
    model: GAPQNet,
    train_dataset: PostureQualityDataset,
    val_dataset: PostureQualityDataset,
    config: TrainingConfig,
    gapqnet_config: GAPQNetConfig,
    output_dir: str,
    resume_from: Optional[str] = None,
) -> Dict[str, float]:
    """
    Train GA-PQNet with full training infrastructure.

    Parameters
    ----------
    model : GAPQNet
    train_dataset, val_dataset : PostureQualityDataset
    config : TrainingConfig
    gapqnet_config : GAPQNetConfig
    output_dir : str
    resume_from : str, optional
        Path to checkpoint for resuming.

    Returns
    -------
    dict
        Final metrics: best_quality_loss, best_epoch, etc.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Adjacency matrix (shared across all samples)
    adj = train_dataset.adjacency.to(device)

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size * 2,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.optimizer.lr,
        weight_decay=config.optimizer.weight_decay,
        betas=tuple(config.optimizer.betas),
    )

    # Scheduler with warmup
    # NOTE: We intentionally set `T_max` to the total number of training
    # epochs (`config.epochs`) so the cosine annealing schedule spans the
    # entire training run. This means any `training.scheduler.T_max` value
    # present in YAML is informational only; the runtime schedule follows
    # `config.epochs` to avoid accidental mismatch between epochs and T_max.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.epochs,
        eta_min=config.scheduler.eta_min,
    )

    # Loss
    criterion = GAPQNetLoss()

    # EMA
    ema = ModelEMA(model, decay=config.ema_decay) if config.ema_decay > 0 else None

    # Mixed precision
    scaler = torch.amp.GradScaler("cuda") if config.mixed_precision else None

    # Early stopping
    early_stopper = EarlyStopping(
        patience=config.early_stopping_patience,
        mode="min",  # Minimise quality loss
    )

    # Logger
    exp_logger = PoseGuardLogger(
        name="gapqnet_train",
        log_dir=os.path.join(output_dir, "logs"),
    )

    # Resume
    start_epoch = 0
    best_metric = float("inf")
    if resume_from is not None:
        ckpt = load_checkpoint(resume_from, model, optimizer, scheduler, ema)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_metric = ckpt.get("best_metric", float("inf"))
        logger.info("Resumed from epoch %d", start_epoch)

    # Checkpoint directory
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # ── Training Loop ───────────────────────────────────────────
    global_step = start_epoch * len(train_loader)

    for epoch in range(start_epoch, config.epochs):
        model.train()
        epoch_losses = []

        for batch_idx, batch in enumerate(train_loader):
            node_feats = batch["node_features"].to(device)
            exercise_ids = batch["exercise_id"].to(device)
            quality_targets = batch["quality_score"].to(device)

            # Forward pass (with mixed precision)
            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    predictions = model(node_feats, adj, exercise_ids)
                    losses = criterion(
                        predictions,
                        {"quality_score": quality_targets},
                    )
                    loss = losses["total_loss"] / config.gradient_accumulation_steps

                scaler.scale(loss).backward()

                if (batch_idx + 1) % config.gradient_accumulation_steps == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    if ema is not None:
                        ema.update(model)
            else:
                predictions = model(node_feats, adj, exercise_ids)
                losses = criterion(
                    predictions,
                    {"quality_score": quality_targets},
                )
                loss = losses["total_loss"] / config.gradient_accumulation_steps
                loss.backward()

                if (batch_idx + 1) % config.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    if ema is not None:
                        ema.update(model)

            epoch_losses.append(float(losses["total_loss"]))
            global_step += 1

            # Logging
            if batch_idx % config.log_interval == 0:
                exp_logger.log_scalar("train/loss", float(losses["total_loss"]), global_step)
                exp_logger.log_scalar("train/quality_loss", float(losses["quality_loss"]), global_step)
                exp_logger.log_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)

        # Scheduler step
        scheduler.step()

        # ── Validation ──────────────────────────────────────────
        if (epoch + 1) % config.eval_interval == 0:
            val_metrics = _validate_gapqnet(model, val_loader, criterion, adj, device, ema)

            exp_logger.info(
                "Epoch %d/%d | Train Loss: %.4f | Val Loss: %.4f | Val Q-Loss: %.4f",
                epoch + 1, config.epochs,
                np.mean(epoch_losses),
                val_metrics["total_loss"],
                val_metrics["quality_loss"],
            )

            exp_logger.log_scalar("val/loss", val_metrics["total_loss"], epoch)
            exp_logger.log_scalar("val/quality_loss", val_metrics["quality_loss"], epoch)

            # Check for best model
            if val_metrics["quality_loss"] < best_metric:
                best_metric = val_metrics["quality_loss"]
                save_checkpoint(
                    os.path.join(ckpt_dir, "best.pth"),
                    model, optimizer, scheduler, ema,
                    epoch=epoch, best_metric=best_metric,
                )

            # Early stopping
            if early_stopper(val_metrics["quality_loss"]):
                exp_logger.info("Early stopping at epoch %d", epoch + 1)
                break

        # Periodic checkpoint
        if (epoch + 1) % config.save_interval == 0:
            save_checkpoint(
                os.path.join(ckpt_dir, f"epoch_{epoch + 1}.pth"),
                model, optimizer, scheduler, ema,
                epoch=epoch, best_metric=best_metric,
            )

    # Save final model
    save_checkpoint(
        os.path.join(ckpt_dir, "final.pth"),
        model, optimizer, scheduler, ema,
        epoch=config.epochs - 1, best_metric=best_metric,
    )

    exp_logger.close()

    return {
        "best_quality_loss": best_metric,
        "final_epoch": epoch + 1,
    }


def _validate_gapqnet(
    model: GAPQNet,
    val_loader: DataLoader,
    criterion: GAPQNetLoss,
    adj: torch.Tensor,
    device: torch.device,
    ema: Optional[ModelEMA] = None,
) -> Dict[str, float]:
    """Run validation and return averaged metrics."""
    if ema is not None:
        ema.apply_shadow(model)

    model.eval()
    total_losses = {"total_loss": 0.0, "quality_loss": 0.0, "entropy_loss": 0.0}
    n_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            node_feats = batch["node_features"].to(device)
            exercise_ids = batch["exercise_id"].to(device)
            quality_targets = batch["quality_score"].to(device)

            predictions = model(node_feats, adj, exercise_ids)
            losses = criterion(predictions, {"quality_score": quality_targets})

            for k in total_losses:
                total_losses[k] += float(losses[k])
            n_batches += 1

    if ema is not None:
        ema.restore(model)

    return {k: v / max(n_batches, 1) for k, v in total_losses.items()}
