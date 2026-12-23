"""Lookback/horizon windowing of realization time series."""

from dataclasses import dataclass

import numpy as np

from dmf.config import DataConfig
from dmf.typedefs import FloatArray, IntArray

__all__ = [
    "WindowSpec",
    "make_windows",
    "n_windows",
    "window_spec_from_config",
    "window_start_indices",
]


@dataclass(frozen=True)
class WindowSpec:
    """Geometry of the supervised windowing task."""

    lookback: int
    horizons: tuple[int, ...]
    stride: int

    @property
    def max_horizon(self) -> int:
        """Longest forecast horizon, samples."""
        if not self.horizons:
            raise ValueError("WindowSpec.horizons must be non-empty")
        return max(self.horizons)

    @property
    def total_length(self) -> int:
        """Samples consumed by one window, `lookback + max_horizon`."""
        return self.lookback + self.max_horizon


def window_spec_from_config(cfg: DataConfig) -> WindowSpec:
    """Derive the window geometry from a task configuration."""
    return WindowSpec(lookback=cfg.lookback, horizons=tuple(cfg.horizons), stride=cfg.stride)


def n_windows(n_samples: int, spec: WindowSpec) -> int:
    """Count the windows obtainable from a single realization."""
    if spec.stride <= 0:
        raise ValueError(f"window stride must be positive, got {spec.stride}")
    if n_samples < spec.total_length:
        return 0
    return (n_samples - spec.total_length) // spec.stride + 1


def window_start_indices(n_samples: int, spec: WindowSpec) -> IntArray:
    """Compute the start sample index of every window in a realization."""
    count = n_windows(n_samples, spec)
    return np.arange(count, dtype=np.int64) * spec.stride


def make_windows(series: FloatArray, spec: WindowSpec) -> tuple[FloatArray, FloatArray]:
    """Cut one realization into input/target window pairs."""
    if series.ndim != 2:
        raise ValueError(f"series must be 2-D (n_samples, n_channels), got shape {series.shape}")
    n_samples = series.shape[0]
    if n_samples < spec.total_length:
        raise ValueError(
            f"realization of {n_samples} samples is shorter than the window total length "
            f"{spec.total_length} (lookback {spec.lookback} + max horizon {spec.max_horizon})"
        )
    starts = window_start_indices(n_samples, spec)
    lookback_offsets = np.arange(spec.lookback, dtype=np.int64)
    horizon_offsets = spec.lookback + np.arange(spec.max_horizon, dtype=np.int64)
    x: FloatArray = series[starts[:, None] + lookback_offsets[None, :], :]
    y: FloatArray = series[starts[:, None] + horizon_offsets[None, :], :]
    return x, y
