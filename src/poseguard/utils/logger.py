"""
poseguard.utils.logger
======================
Structured logging with Rich console and TensorBoard integration.

Every experiment gets a timestamped log directory under
``outputs/<experiment_name>/logs/``.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from rich.logging import RichHandler

    _HAS_RICH = True
except ImportError:
    _HAS_RICH = False

try:
    from torch.utils.tensorboard import SummaryWriter

    _HAS_TB = True
except ImportError:
    _HAS_TB = False


class PoseGuardLogger:
    """
    Unified logger that writes to:
      1. Console (Rich-formatted or stdlib).
      2. File   (plain text, timestamped).
      3. TensorBoard (scalars / images / text).

    Parameters
    ----------
    name : str
        Logger name (usually the module path).
    log_dir : str
        Root directory for log files and TensorBoard events.
    level : int
        Logging level (default ``logging.INFO``).
    use_tensorboard : bool
        Whether to create a TensorBoard ``SummaryWriter``.
    """

    def __init__(
        self,
        name: str = "poseguard",
        log_dir: str = "outputs/default/logs",
        level: int = logging.INFO,
        use_tensorboard: bool = True,
    ) -> None:
        self.name = name
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # ── Python logger ────────────────────────────────────────
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)
        self._logger.propagate = False

        # Avoid duplicate handlers on repeated init
        if not self._logger.handlers:
            # Console handler
            if _HAS_RICH:
                ch = RichHandler(
                    rich_tracebacks=True,
                    show_time=True,
                    show_path=False,
                )
            else:
                ch = logging.StreamHandler(sys.stdout)
            ch.setLevel(level)
            fmt = logging.Formatter("%(message)s", datefmt="[%X]")
            ch.setFormatter(fmt)
            self._logger.addHandler(ch)

            # File handler
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fh = logging.FileHandler(
                os.path.join(log_dir, f"{name}_{timestamp}.log"),
                encoding="utf-8",
            )
            fh.setLevel(level)
            fh.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
                )
            )
            self._logger.addHandler(fh)

        # ── TensorBoard ──────────────────────────────────────────
        self._tb_writer: Optional[SummaryWriter] = None
        if use_tensorboard and _HAS_TB:
            tb_dir = os.path.join(log_dir, "tensorboard")
            os.makedirs(tb_dir, exist_ok=True)
            self._tb_writer = SummaryWriter(log_dir=tb_dir)

    # ── Standard logging proxies ─────────────────────────────────

    def info(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.info(msg, *args, **kwargs)

    def debug(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.debug(msg, *args, **kwargs)

    def warning(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.error(msg, *args, **kwargs)

    def critical(self, msg: str, *args: Any, **kwargs: Any) -> None:
        self._logger.critical(msg, *args, **kwargs)

    # ── TensorBoard helpers ──────────────────────────────────────

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log a single scalar to TensorBoard."""
        if self._tb_writer is not None:
            self._tb_writer.add_scalar(tag, value, step)

    def log_scalars(
        self, main_tag: str, tag_scalar_dict: Dict[str, float], step: int
    ) -> None:
        """Log multiple scalars under a group tag."""
        if self._tb_writer is not None:
            self._tb_writer.add_scalars(main_tag, tag_scalar_dict, step)

    def log_image(self, tag: str, img_tensor: Any, step: int) -> None:
        """Log an image tensor (C×H×W, float [0,1])."""
        if self._tb_writer is not None:
            self._tb_writer.add_image(tag, img_tensor, step)

    def log_text(self, tag: str, text: str, step: int) -> None:
        """Log text (e.g. feedback strings)."""
        if self._tb_writer is not None:
            self._tb_writer.add_text(tag, text, step)

    def log_histogram(self, tag: str, values: Any, step: int) -> None:
        """Log a histogram of values."""
        if self._tb_writer is not None:
            self._tb_writer.add_histogram(tag, values, step)

    def log_hyperparams(self, hparams: Dict[str, Any], metrics: Dict[str, float]) -> None:
        """Log hyperparameters and their associated metrics."""
        if self._tb_writer is not None:
            self._tb_writer.add_hparams(hparams, metrics)

    # ── Lifecycle ────────────────────────────────────────────────

    def flush(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.flush()

    def close(self) -> None:
        if self._tb_writer is not None:
            self._tb_writer.close()
            self._tb_writer = None


def get_logger(
    name: str = "poseguard",
    log_dir: str = "outputs/default/logs",
    use_tensorboard: bool = True,
) -> PoseGuardLogger:
    """Factory function for PoseGuardLogger."""
    return PoseGuardLogger(name=name, log_dir=log_dir, use_tensorboard=use_tensorboard)


def setup_logging(
    level: int = logging.INFO,
    log_dir: str = "outputs/default/logs",
) -> None:
    """
    Configure the root 'poseguard' logger for console and file output.

    This is a convenience entry-point for notebooks and scripts that
    just need basic structured logging without TensorBoard.

    Parameters
    ----------
    level : int
        Logging level (default INFO).
    log_dir : str
        Directory for log files.
    """
    root = logging.getLogger("poseguard")
    if root.handlers:
        return  # Already configured — avoid duplicate handlers

    root.setLevel(level)

    # Console handler
    if _HAS_RICH:
        ch = RichHandler(rich_tracebacks=True, show_time=True, show_path=False)
    else:
        ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))
    root.addHandler(ch)

    # Optional file handler
    os.makedirs(log_dir, exist_ok=True)
    from datetime import datetime as _dt
    fh = logging.FileHandler(
        os.path.join(log_dir, f"poseguard_{_dt.now().strftime('%Y%m%d_%H%M%S')}.log"),
        encoding="utf-8",
    )
    fh.setLevel(level)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s"))
    root.addHandler(fh)
