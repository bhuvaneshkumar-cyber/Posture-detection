"""
poseguard.models.temporal_filter
================================
OneEuro Filter for real-time keypoint smoothing.

Design Philosophy
-----------------
For quasi-static yoga poses and slow fitness movements, heavy temporal
models (MotionBERT, PoseFormer) add 10–15 ms latency without
meaningful accuracy gain.  The OneEuro filter provides jitter-free
smoothing at <0.1 ms with adaptive bandwidth:

  - Low-speed movements → heavy smoothing (removes jitter).
  - High-speed movements → light smoothing (preserves responsiveness).

This is mathematically equivalent to a first-order low-pass filter
with a speed-adaptive cutoff frequency.

References
----------
- Casiez et al., "1€ Filter: A Simple Speed-based Low-pass Filter
  for Noisy Input in Interactive Systems," CHI 2012.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


class OneEuroFilter1D:
    """
    1€ filter for a single scalar signal.

    Parameters
    ----------
    min_cutoff : float
        Minimum cutoff frequency (Hz).  Higher = smoother at rest.
    beta : float
        Speed coefficient.  Higher = less lag during fast motion.
    d_cutoff : float
        Cutoff frequency for the derivative computation.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self._x_prev: Optional[float] = None
        self._raw_x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    def __call__(self, x: float, t: float) -> float:
        """
        Filter a new sample.

        Parameters
        ----------
        x : float
            Raw input value.
        t : float
            Timestamp in seconds.

        Returns
        -------
        float
            Filtered value.
        """
        if self._t_prev is None:
            # First sample — no filtering possible
            self._x_prev = x
            self._raw_x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        dt = t - self._t_prev
        if dt <= 0:
            dt = 1e-6  # Guard against zero/negative dt

        # Derivative estimation using raw signal to eliminate double lag
        alpha_d = self._smoothing_factor(dt, self.d_cutoff)
        dx = (x - self._raw_x_prev) / dt
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        # Adaptive cutoff based on speed
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)

        # Signal filtering
        alpha = self._smoothing_factor(dt, cutoff)
        x_hat = alpha * x + (1.0 - alpha) * self._x_prev

        # Update state
        self._raw_x_prev = x
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t

        return x_hat

    @staticmethod
    def _smoothing_factor(dt: float, cutoff: float) -> float:
        """Compute the exponential smoothing factor α."""
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        """Reset filter state (e.g. when a new person is detected)."""
        self._x_prev = None
        self._raw_x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


class OneEuroFilterND:
    """
    N-dimensional OneEuro filter for keypoint arrays.

    Maintains an independent 1-D filter per scalar component.
    For 17 keypoints × 2 coordinates = 34 independent filters.

    Parameters
    ----------
    num_points : int
        Number of points (e.g. 17 keypoints).
    num_dims : int
        Number of dimensions per point (2 for x,y; 3 for x,y,z).
    min_cutoff, beta, d_cutoff : float
        OneEuro filter parameters (see ``OneEuroFilter1D``).
    """

    def __init__(
        self,
        num_points: int = 17,
        num_dims: int = 2,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self.num_points = num_points
        self.num_dims = num_dims

        self.filters = [
            [
                OneEuroFilter1D(min_cutoff, beta, d_cutoff)
                for _ in range(num_dims)
            ]
            for _ in range(num_points)
        ]

    def __call__(
        self,
        keypoints: np.ndarray,
        timestamp: float,
        confidence_mask: Optional[np.ndarray] = None,
        conf_threshold: float = 0.3,
    ) -> np.ndarray:
        """
        Filter a full keypoint array.

        Parameters
        ----------
        keypoints : np.ndarray
            Shape (num_points, 2+).  Columns beyond ``num_dims``
            (e.g. confidence) are passed through unfiltered.
        timestamp : float
            Current frame timestamp in seconds.
        confidence_mask : np.ndarray, optional
            Shape (num_points,).  Only filter joints above threshold.
        conf_threshold : float
            Minimum confidence for filtering.

        Returns
        -------
        np.ndarray
            Filtered keypoints (same shape as input).
        """
        result = keypoints.copy()

        for i in range(min(self.num_points, keypoints.shape[0])):
            # Skip low-confidence joints
            if confidence_mask is not None and confidence_mask[i] < conf_threshold:
                continue
            if keypoints.shape[1] > 2 and keypoints[i, 2] < conf_threshold:
                continue

            for d in range(self.num_dims):
                result[i, d] = self.filters[i][d](float(keypoints[i, d]), timestamp)

        return result

    def reset(self) -> None:
        """Reset all sub-filters."""
        for point_filters in self.filters:
            for f in point_filters:
                f.reset()


class KeypointSmoother:
    """
    High-level smoothing interface for the PoseGuard pipeline.

    Wraps ``OneEuroFilterND`` and manages per-person filter instances.
    For the single-person yoga use-case, there is one persistent filter.

    Parameters
    ----------
    min_cutoff : float
        Baseline smoothing. 1.0 is a good default for 30 FPS video.
    beta : float
        Speed adaptation. 0.007 is conservative (good for yoga).
    d_cutoff : float
        Derivative smoothing. 1.0 is standard.
    num_keypoints : int
        Number of skeleton keypoints.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
        num_keypoints: int = 17,
        fps: float = 30.0,
    ) -> None:
        self.filter = OneEuroFilterND(
            num_points=num_keypoints,
            num_dims=2,
            min_cutoff=min_cutoff,
            beta=beta,
            d_cutoff=d_cutoff,
        )
        self.fps = fps
        self._frame_count = 0

    def smooth(
        self,
        keypoints: np.ndarray,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """
        Smooth keypoints for the current frame.

        Parameters
        ----------
        keypoints : np.ndarray
            Shape (17, 3) — [x, y, confidence].
        fps : float, optional
            Video frame rate (used to compute timestamps). Defaults to self.fps.

        Returns
        -------
        np.ndarray
            Smoothed keypoints (17, 3).
        """
        effective_fps = fps if fps is not None else self.fps
        timestamp = self._frame_count / max(effective_fps, 1.0)
        self._frame_count += 1

        smoothed = self.filter(
            keypoints,
            timestamp=timestamp,
            conf_threshold=0.3,
        )

        return smoothed

    def reset(self) -> None:
        """Reset the smoother (e.g. on scene change)."""
        self.filter.reset()
        self._frame_count = 0
