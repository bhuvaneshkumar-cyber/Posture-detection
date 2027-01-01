"""
poseguard.training.train_gapqnet
================================
Training loop for GA-PQNet (Graph-Attention Posture Quality Network).

Supports:
  - Mixed-precision training (AMP)
  - EMA (Exponential Moving Average)
  - Gradient accumulation
  - Cosine learning-rate annealing
  - Early stopping
  - TensorBoard logging
  - Checkpoint save/resume
"""

from __future__ import annotations

import logging
import os
import random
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
from ..biomechanics.feature_extractor import BiomechanicalFeatureExtractor
from ..models.gapqnet import build_node_features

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
        groups: Optional[List[str]] = None,  # (N,) source clip/folder of each sample
    ) -> None:
        self.node_features = torch.from_numpy(node_features).float()
        self.exercise_ids = torch.from_numpy(exercise_ids).long()
        self.quality_scores = torch.from_numpy(quality_scores).float().unsqueeze(-1)
        self.adjacency = torch.from_numpy(adjacency).float()
        self.groups = list(groups) if groups is not None else [""] * len(self)

    def __len__(self) -> int:
        return self.node_features.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "node_features": self.node_features[idx],
            "exercise_id": self.exercise_ids[idx],
            "quality_score": self.quality_scores[idx],
        }

def _derive_frame_bounds(keypoints: np.ndarray) -> Tuple[int, int]:
    """Derive image-like bounds for pose coordinates without magic dimensions."""
    visible = keypoints[:, 2] > 0
    if not np.any(visible):
        return 1, 1
    x_max = float(np.max(keypoints[visible, 0]))
    y_max = float(np.max(keypoints[visible, 1]))
    return max(1, int(np.ceil(x_max + 1))), max(1, int(np.ceil(y_max + 1)))


def _coerce_keypoints(frame: object, is_3d: bool = False) -> Optional[np.ndarray]:
    """Convert a serialized pose frame to the canonical COCO-17 format."""
    frame_arr = np.asarray(frame, dtype=np.float32)
    if frame_arr.ndim == 1:
        if frame_arr.size % 3 == 0:
            frame_arr = frame_arr.reshape(-1, 3)
        elif frame_arr.size % 2 == 0:
            frame_arr = frame_arr.reshape(-1, 2)
        else:
            return None

    if frame_arr.ndim != 2 or frame_arr.shape[1] not in (2, 3):
        return None

    if is_3d:
        if frame_arr.shape[1] != 3:
            return None
        keypoints = np.concatenate(
            [frame_arr[:, :2], np.ones((frame_arr.shape[0], 1), dtype=np.float32)],
            axis=1,
        )
        keypoints[:, :2] -= keypoints[:, :2].min(axis=0)
    elif frame_arr.shape[1] == 2:
        keypoints = np.concatenate(
            [frame_arr, np.ones((frame_arr.shape[0], 1), dtype=np.float32)],
            axis=1,
        )
    else:
        keypoints = frame_arr

    if keypoints.shape[0] < 17:
        return None
    return keypoints[:17].astype(np.float32, copy=False)


def _infer_labels(path: str, metadata: Optional[dict] = None) -> Tuple[int, Optional[float]]:
    """
    Infer exercise and quality labels from metadata, then path components.

    Quality is returned as ``Optional[float]``: ``None`` means "no ground
    truth quality label is available for this sample". Fit3D annotations
    (mocap exercise data with no posture-correctness ground truth) will
    always hit this path, since they have neither an explicit
    ``quality_score`` in their metadata nor a "correct"/"incorrect" token
    in their file path.

    IMPORTANT: this function used to silently default unlabeled samples to
    quality=1.0, which meant every Fit3D frame was fabricated as "perfect
    posture" -- a real bug caught in the audit session, since the model
    was then trained to believe *all* Fit3D poses (good, bad, or anything
    in between) deserve the maximum quality score. Callers MUST treat a
    ``None`` return as "exclude this sample from the quality regression
    loss" rather than coercing it to a number.
    """
    metadata = metadata or {}
    path_lower = str(path).lower()

    exercise_id = metadata.get("exercise_id")
    if exercise_id is None:
        exercise_id = 0
        for token, candidate in (("squat", 1), ("push", 2), ("warmup", 3)):
            if token in path_lower:
                exercise_id = candidate
                break

    quality = metadata.get("quality_score")
    if quality is None:
        if any(token in path_lower for token in ("incorrect", "wrong", "bad")):
            quality = 0.0
        elif any(token in path_lower for token in ("correct", "right", "good")):
            quality = 1.0
        else:
            # No explicit label and no correctness token in the path --
            # do NOT guess. Signal "unlabeled" to the caller.
            return int(exercise_id), None

    return int(exercise_id), float(np.clip(quality, 0.0, 1.0))


def _seed_worker(worker_id: int) -> None:
    """Seed Python, NumPy, and PyTorch in each DataLoader worker."""
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_gapqnet_data_from_path(path: str, adjacency: np.ndarray) -> PostureQualityDataset:
    """Load pose annotations into a PostureQualityDataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path not found: {path}")
        
    json_files = []
    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            names = set(files)
            for file in files:
                if not file.endswith('.json'):
                    continue
                # A converted Mendeley directory holds three JSON files
                # describing the same images. Loading all of them would add
                # every sample twice (once unlabeled) and let duplicates
                # straddle the train/val split, leaking val into train.
                if file == "quality_labels.json":
                    continue  # label sidecar, merged in below
                if file == "annotations.json" and "annotations_with_quality.json" in names:
                    continue  # superseded by the merged file
                json_files.append(os.path.join(root, file))
    else:
        json_files = [path]
        
    if not json_files:
        raise FileNotFoundError(f"No .json annotation files found in {path}")
        
    node_features_list = []
    exercise_ids_list = []
    quality_scores_list = []
    groups_list = []
    num_unlabeled_skipped = 0
    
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
                
                # COCO's third column is a visibility flag (0/1/2), not the
                # [0, 1] confidence the model sees at inference.
                kps = np.array(kps_flat, dtype=np.float32).reshape(17, 3)
                kps[:, 2] = ann.get("keypoint_scores", kps[:, 2] > 0)
                extractor = BiomechanicalFeatureExtractor()
                biomech_feats = extractor.extract(kps, img_w, img_h)
                node_feats = build_node_features(kps, biomech_feats)
                
                ex_id, quality = _infer_labels(
                    ann_path,
                    {**data, **ann},
                )
                if quality is None:
                    # No ground-truth quality label for this sample (e.g.
                    # a Fit3D-derived COCO file with no quality_score and
                    # no correct/incorrect token in its path). Skip it
                    # rather than fabricating a label -- see _infer_labels.
                    num_unlabeled_skipped += 1
                    continue

                node_features_list.append(node_feats)
                exercise_ids_list.append(ex_id)
                quality_scores_list.append(quality)
                groups_list.append(os.path.dirname(img_info.get("file_name", "")) or ann_path)

        # 2. Generic / Fit3D / Mendeley Formats
        else:
            frames = []
            is_3d = False
            file_metadata = data if isinstance(data, dict) else {}
            if isinstance(data, dict):
                # Check known keys
                if "joints3d_25" in data:
                    frames = data["joints3d_25"]
                    is_3d = True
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

            # A JSON file may contain one pose as (joints, coordinates) or a
            # sequence of poses as (frames, joints, coordinates).
            frames_array = np.asarray(frames, dtype=object)
            if frames_array.ndim == 2 and frames_array.shape[1] in (2, 3):
                frames = [frames]
                
            for frame in frames:
                frame_metadata = frame if isinstance(frame, dict) else file_metadata
                frame_values = (
                    frame.get("keypoints", frame.get("joints", []))
                    if isinstance(frame, dict)
                    else frame
                )
                kps = _coerce_keypoints(frame_values, is_3d=is_3d)
                if kps is None:
                    continue
                    
                img_w, img_h = _derive_frame_bounds(kps)
                extractor = BiomechanicalFeatureExtractor()
                biomech_feats = extractor.extract(kps, img_w, img_h)
                node_feats = build_node_features(kps, biomech_feats)
                
                ex_id, quality = _infer_labels(ann_path, frame_metadata)
                if quality is None:
                    # Same rule as the COCO-format branch above: no
                    # fabricated labels. This is the branch Fit3D's
                    # "joints3d_25"/"joints" JSON normally lands in.
                    num_unlabeled_skipped += 1
                    continue

                node_features_list.append(node_feats)
                exercise_ids_list.append(ex_id)
                quality_scores_list.append(quality)
                groups_list.append(ann_path)

    if num_unlabeled_skipped:
        logger.warning(
            "Skipped %d sample(s) with no quality ground truth (no "
            "quality_score in metadata and no correct/incorrect token in "
            "the file path). These were excluded from GA-PQNet's quality "
            "regression loss rather than being labeled quality=1.0.",
            num_unlabeled_skipped,
        )

    if not node_features_list:
        raise ValueError(
            f"No valid annotations found in {path}: every sample lacked either "
            "detected keypoints or a quality label."
        )
        
    return PostureQualityDataset(
        node_features=np.stack(node_features_list).astype(np.float32),
        exercise_ids=np.array(exercise_ids_list, dtype=np.int64),
        quality_scores=np.array(quality_scores_list, dtype=np.float32),
        adjacency=adjacency,
        groups=groups_list,
    )


def split_train_val(
    dataset: PostureQualityDataset,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> Tuple[PostureQualityDataset, PostureQualityDataset]:
    """
    Split into disjoint train/val subsets, holding out one contiguous block of
    each source clip/folder (``dataset.groups``).

    Neighbouring Mendeley images are near-identical frames of the same person,
    so a shuffled per-image split puts copies of the training frames in
    validation and reports a flattering score. ``seed`` picks where the block
    sits in each group.
    """
    n = len(dataset)
    if n < 2:
        raise ValueError(
            f"Dataset has only {n} sample(s); need at least 2 to form a "
            "train/val split."
        )

    members: Dict[str, List[int]] = {}
    for i, group in enumerate(dataset.groups):
        members.setdefault(group, []).append(i)

    rng = np.random.RandomState(seed)
    is_val = np.zeros(n, dtype=bool)
    for idx in members.values():
        n_val = int(round(len(idx) * val_fraction))
        start = rng.randint(len(idx) - n_val + 1)
        is_val[idx[start:start + n_val]] = True
    if not is_val.any():  # every group is tiny
        is_val[-1] = True
    if is_val.all():
        is_val[0] = False
    val_idx, train_idx = np.flatnonzero(is_val), np.flatnonzero(~is_val)

    node_features = dataset.node_features.numpy()
    exercise_ids = dataset.exercise_ids.numpy()
    # quality_scores is stored as (N, 1); flatten back to (N,)
    quality_scores = dataset.quality_scores.numpy().reshape(-1)
    adjacency = dataset.adjacency.numpy()

    def _subset(idx: np.ndarray) -> PostureQualityDataset:
        return PostureQualityDataset(
            node_features=node_features[idx].copy(),
            exercise_ids=exercise_ids[idx].copy(),
            quality_scores=quality_scores[idx].copy(),
            adjacency=adjacency.copy(),
            groups=[dataset.groups[i] for i in idx],
        )

    train_subset = _subset(train_idx)
    val_subset = _subset(val_idx)
    logger.info(
        "split_train_val: %d total -> %d train / %d val (val_fraction=%.2f, seed=%d)",
        n, len(train_subset), len(val_subset), val_fraction, seed,
    )
    return train_subset, val_subset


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
        Final metrics: best_quality_loss, val_accuracy, final_epoch.
        ``model`` itself is left holding the best validated weights.
    """
    num_exercises = model.exercise_attention.exercise_embedding.num_embeddings
    max_exercise = int(max(ds.exercise_ids.max() for ds in (train_dataset, val_dataset)))
    if max_exercise >= num_exercises:
        raise ValueError(
            f"Dataset contains exercise_id={max_exercise} but the model was "
            f"built with num_exercises={num_exercises}."
        )

    # Fit once. Fine-tuning must keep the statistics its weights were trained on.
    if torch.equal(model.feature_std, torch.ones_like(model.feature_std)):
        model.fit_normalizer(train_dataset.node_features)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Adjacency matrix (shared across all samples)
    adj = train_dataset.adjacency.to(device)

    # Data loaders
    loader_generator = torch.Generator()
    loader_generator.manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        worker_init_fn=_seed_worker,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size * 2,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        worker_init_fn=_seed_worker,
        generator=loader_generator,
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.optimizer.lr,
        weight_decay=config.optimizer.weight_decay,
        betas=tuple(config.optimizer.betas),
    )

    # Cosine annealing over exactly this run.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.scheduler.eta_min,
    )

    # Loss
    criterion = GAPQNetLoss()

    # EMA
    ema = ModelEMA(model, decay=config.ema_decay) if config.ema_decay > 0 else None

    # Mixed precision
    use_amp = config.mixed_precision and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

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

            with torch.amp.autocast("cuda", enabled=use_amp):
                predictions = model(node_feats, adj, exercise_ids)
                losses = criterion(predictions, {"quality_score": quality_targets})
                loss = losses["total_loss"] / config.gradient_accumulation_steps
            scaler.scale(loss).backward()

            if (
                (batch_idx + 1) % config.gradient_accumulation_steps == 0
                or batch_idx + 1 == len(train_loader)
            ):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                if ema is not None:
                    ema.update(model)

            epoch_losses.append(losses["total_loss"].detach().item())
            global_step += 1

            # Logging
            if batch_idx % config.log_interval == 0:
                exp_logger.log_scalar("train/loss", losses["total_loss"].detach().item(), global_step)
                exp_logger.log_scalar("train/quality_loss", losses["quality_loss"].detach().item(), global_step)
                exp_logger.log_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)

        # Scheduler step
        scheduler.step()

        # ── Validation ──────────────────────────────────────────
        # The last epoch always validates, not just every eval_interval-th
        # one: otherwise a run shorter than eval_interval (or one whose
        # epoch count is not a multiple of it) never validates, best.pth is
        # never written, and the Stage 2 fine-tune step fails on its
        # "checkpoint not found" assertion.
        is_last_epoch = (epoch + 1) == config.epochs
        if (epoch + 1) % config.eval_interval == 0 or is_last_epoch:
            val_metrics = _validate_gapqnet(model, val_loader, criterion, adj, device, ema)

            exp_logger.info(
                "Epoch %d/%d | Train Loss: %.4f | Val Q-Loss: %.4f | Val Acc: %.3f",
                epoch + 1, config.epochs,
                np.mean(epoch_losses),
                val_metrics["quality_loss"],
                val_metrics["accuracy"],
            )

            exp_logger.log_scalar("val/loss", val_metrics["total_loss"], epoch)
            exp_logger.log_scalar("val/quality_loss", val_metrics["quality_loss"], epoch)
            exp_logger.log_scalar("val/accuracy", val_metrics["accuracy"], epoch)

            # Check for best model
            if val_metrics["quality_loss"] < best_metric:
                best_metric = val_metrics["quality_loss"]
                # Validation ran on the EMA weights, so those are what
                # model_state_dict must hold for best.pth to be that model.
                if ema is not None:
                    ema.apply_shadow(model)
                save_checkpoint(
                    os.path.join(ckpt_dir, "best.pth"),
                    model, optimizer, scheduler, ema,
                    epoch=epoch, best_metric=best_metric,
                    extra={"val_accuracy": val_metrics["accuracy"]},
                )
                if ema is not None:
                    ema.restore(model)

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

    # Hand back the validated weights, not whatever the last step left behind.
    best_path = os.path.join(ckpt_dir, "best.pth")
    best = load_checkpoint(best_path, model) if os.path.isfile(best_path) else {}

    return {
        "best_quality_loss": best_metric,
        "val_accuracy": best.get("extra", {}).get("val_accuracy", float("nan")),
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
    total_losses = {
        "total_loss": 0.0, "quality_loss": 0.0, "entropy_loss": 0.0, "accuracy": 0.0,
    }
    n_samples = 0

    with torch.no_grad():
        for batch in val_loader:
            node_feats = batch["node_features"].to(device)
            exercise_ids = batch["exercise_id"].to(device)
            quality_targets = batch["quality_score"].to(device)

            predictions = model(node_feats, adj, exercise_ids)
            losses = criterion(predictions, {"quality_score": quality_targets})

            losses["accuracy"] = (
                (predictions["quality_score"] >= 0.5) == (quality_targets >= 0.5)
            ).float().mean()

            # Weight by batch size: the last batch is usually smaller.
            for k in total_losses:
                total_losses[k] += float(losses[k]) * len(node_feats)
            n_samples += len(node_feats)

    if ema is not None:
        ema.restore(model)

    return {k: v / max(n_samples, 1) for k, v in total_losses.items()}
