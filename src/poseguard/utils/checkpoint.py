"""
poseguard.utils.checkpoint
==========================
Checkpoint save / load / resume utilities with EMA support.

Design Philosophy
-----------------
Checkpoints store *everything* needed for perfect resumption:
  model_state_dict, optimizer_state_dict, scheduler_state_dict,
  ema_state_dict, epoch, best_metric, rng_states.
"""

from __future__ import annotations

import os
import copy
import glob
import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class ModelEMA:
    """
    Exponential Moving Average of model parameters (Polyak averaging).

    Maintains a shadow copy of parameters that is updated each step:
        shadow = decay * shadow + (1 - decay) * param

    ``decay`` is ramped up over the first updates. Without the ramp, 0.9998
    needs thousands of steps to forget the random initialisation, and every
    early validation scores a nearly untrained model.

    References
    ----------
    Polyak & Juditsky, "Acceleration of Stochastic Approximation," 1992.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9998) -> None:
        self.decay = decay
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow parameters with current model parameters."""
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(decay).add_(param.data, alpha=1.0 - decay)

    def apply_shadow(self, model: nn.Module) -> None:
        """Replace model parameters with shadow (for evaluation)."""
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module) -> None:
        """Restore original parameters after EMA evaluation."""
        for name, param in model.named_parameters():
            if name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> Dict[str, Any]:
        return {"shadow": copy.deepcopy(self.shadow), "num_updates": self.num_updates}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.shadow = copy.deepcopy(state_dict["shadow"])
        self.num_updates = state_dict["num_updates"]


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    ema: Optional[ModelEMA] = None,
    epoch: int = 0,
    best_metric: float = 0.0,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save a training checkpoint.

    Parameters
    ----------
    path : str
        File path (e.g. ``checkpoints/epoch_50.pth``).
    model : nn.Module
        The model to save.
    optimizer, scheduler, ema : optional
        Training state to save for perfect resumption.
    epoch : int
        Current epoch number.
    best_metric : float
        Best validation metric so far.
    extra : dict, optional
        Any additional metadata (e.g. config dict).
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    ckpt: Dict[str, Any] = {
        "epoch": epoch,
        "best_metric": best_metric,
        "model_state_dict": model.state_dict(),
    }

    if optimizer is not None:
        ckpt["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    if ema is not None:
        ckpt["ema_state_dict"] = ema.state_dict()
    if extra is not None:
        ckpt["extra"] = extra

    # Save PyTorch RNG states for reproducible resumption
    ckpt["rng_state"] = {
        "torch": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }

    torch.save(ckpt, path)
    logger.info("Checkpoint saved → %s  (epoch=%d, best=%.4f)", path, epoch, best_metric)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    ema: Optional[ModelEMA] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Load a checkpoint and restore all training state.

    Returns
    -------
    dict
        The full checkpoint dict (includes ``epoch``, ``best_metric``, etc.).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    model.load_state_dict(ckpt["model_state_dict"], strict=strict)
    logger.info("Model weights loaded from %s", path)

    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        logger.info("Optimizer state restored.")

    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        logger.info("Scheduler state restored.")

    if ema is not None and "ema_state_dict" in ckpt:
        ema.load_state_dict(ckpt["ema_state_dict"])
        logger.info("EMA state restored.")

    # Restore RNG states for reproducibility
    if "rng_state" in ckpt:
        torch.random.set_rng_state(ckpt["rng_state"]["torch"])
        if torch.cuda.is_available() and ckpt["rng_state"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(ckpt["rng_state"]["cuda"])

    return ckpt


def find_latest_checkpoint(checkpoint_dir: str) -> Optional[str]:
    """
    Find the most recent checkpoint in a directory.

    Returns
    -------
    str or None
        Path to the latest checkpoint, or None if directory is empty.
    """
    pattern = os.path.join(checkpoint_dir, "*.pth")
    files = sorted(glob.glob(pattern), key=os.path.getmtime)
    return files[-1] if files else None


class EarlyStopping:
    """
    Early stopping with patience.

    Monitors a validation metric and stops training when no improvement
    is observed for ``patience`` consecutive epochs.

    Parameters
    ----------
    patience : int
        Number of epochs without improvement before stopping.
    mode : str
        'max' for metrics like AP, 'min' for metrics like loss.
    delta : float
        Minimum change to qualify as improvement.
    """

    def __init__(
        self,
        patience: int = 20,
        mode: str = "max",
        delta: float = 0.0,
    ) -> None:
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.counter = 0
        self.best_score: Optional[float] = None
        self.should_stop = False

    def __call__(self, metric: float) -> bool:
        """
        Check whether training should stop.

        Returns True if early stopping criterion is met.
        """
        if self.best_score is None:
            self.best_score = metric
            return False

        if self.mode == "max":
            improved = metric > self.best_score + self.delta
        else:
            improved = metric < self.best_score - self.delta

        if improved:
            self.best_score = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True

        return False

    def reset(self) -> None:
        """Reset early stopping state."""
        self.counter = 0
        self.best_score = None
        self.should_stop = False
