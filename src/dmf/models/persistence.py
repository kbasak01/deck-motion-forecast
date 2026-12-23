"""Persistence (the skill-score reference) and damped persistence."""

import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from dmf.models.base import BaseForecaster
from dmf.train.registry import register_model
from dmf.typedefs import BoolArray, FloatArray

__all__ = [
    "DEFAULT_TAU_GRID",
    "TAU_WINDOW_MEAN",
    "DampedPersistence",
    "DecayFit",
    "Persistence",
    "decay_factors",
    "decay_sse",
    "solve_decay_tau",
]

_LOG = logging.getLogger(__name__)

# Search bracket and resolution for the decay constant, samples, log-spaced.
DEFAULT_TAU_GRID: tuple[float, float, int] = (0.05, 2000.0, 4001)

# A decay constant small enough that `exp(-1/tau)` underflows to exactly 0.0 in float32, so
# `DampedPersistence(tau=TAU_WINDOW_MEAN)` is the window-mean forecast.
TAU_WINDOW_MEAN = 1.0e-3


@register_model("persistence")
class Persistence(BaseForecaster):
    """Repeat the last observed value across the whole horizon."""

    FIT_KIND = "none"

    def _predict(self, x: Tensor) -> Tensor:
        """Broadcast the final lookback sample across the horizon."""
        return x[:, -1:, : self.n_target_channels].expand(-1, self.max_horizon, -1)


def decay_factors(tau_samples: FloatArray, max_horizon: int) -> FloatArray:
    """Return the per-horizon decay multipliers."""
    tau = np.asarray(tau_samples, dtype=np.float64)
    if tau.ndim != 1:
        raise ValueError(f"tau_samples must be 1-D, got shape {tau.shape}")
    if np.any(tau <= 0.0):
        raise ValueError(f"decay constants must be positive samples, got {tau.tolist()}")
    if max_horizon < 1:
        raise ValueError(f"max_horizon must be positive, got {max_horizon}")
    lead = np.arange(1, max_horizon + 1, dtype=np.float64)[:, None]
    return np.exp(-lead / tau[None, :])


def decay_sse(
    tau_samples: FloatArray, sxx: FloatArray, sxy: FloatArray, syy: FloatArray
) -> FloatArray:
    """Evaluate the closed-form training SSE of the damped forecast at a given `tau`."""
    sxx = np.asarray(sxx, dtype=np.float64)
    sxy = np.asarray(sxy, dtype=np.float64)
    syy = np.asarray(syy, dtype=np.float64)
    if sxy.ndim != 2 or sxx.shape != (sxy.shape[1],) or syy.shape != (sxy.shape[1],):
        raise ValueError(
            f"inconsistent decay statistics: sxx {sxx.shape}, sxy {sxy.shape}, syy {syy.shape}"
        )
    factors = decay_factors(np.asarray(tau_samples, dtype=np.float64), sxy.shape[0])
    sse = sxx * np.square(factors).sum(axis=0) - 2.0 * (factors * sxy).sum(axis=0) + syy
    return np.asarray(sse, dtype=np.float64)


@dataclass(frozen=True)
class DecayFit:
    """Outcome of fitting the damped-persistence decay constant."""

    tau_samples: FloatArray
    tau_seconds: FloatArray
    sse: FloatArray
    at_grid_boundary: BoolArray
    summary: str


def solve_decay_tau(
    sxx: FloatArray,
    sxy: FloatArray,
    syy: FloatArray,
    fs_hz: float,
    *,
    channels: tuple[str, ...] | None = None,
    grid: tuple[float, float, int] = DEFAULT_TAU_GRID,
) -> DecayFit:
    """Minimise the closed-form decay SSE over `tau`, per channel."""
    if fs_hz <= 0.0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")
    tau_min, tau_max, n_points = grid
    if not 0.0 < tau_min < tau_max or n_points < 3:
        raise ValueError(f"degenerate tau grid {grid}")

    sxy = np.asarray(sxy, dtype=np.float64)
    n_channels = sxy.shape[1] if sxy.ndim == 2 else 0
    log_grid = np.linspace(np.log(tau_min), np.log(tau_max), n_points)
    curve = np.stack([decay_sse(np.exp(u) * np.ones(n_channels), sxx, sxy, syy) for u in log_grid])

    best = np.argmin(curve, axis=0)
    tau = np.empty(n_channels, dtype=np.float64)
    boundary = np.zeros(n_channels, dtype=np.bool_)
    for c in range(n_channels):
        i = int(best[c])
        if i in (0, n_points - 1):
            boundary[c] = True
            tau[c] = float(np.exp(log_grid[i]))
            continue
        u0, u1, u2 = log_grid[i - 1 : i + 2]
        f0, f1, f2 = curve[i - 1 : i + 2, c]
        denom = f0 - 2.0 * f1 + f2
        step = 0.0 if denom <= 0.0 else 0.5 * (f0 - f2) / denom * (u2 - u1)
        tau[c] = float(np.exp(u1 + float(np.clip(step, u0 - u1, u2 - u1))))

    sse = decay_sse(tau, sxx, sxy, syy)
    tau_seconds = tau / fs_hz
    names = channels if channels is not None else tuple(f"c{i}" for i in range(n_channels))
    parts = [
        f"{name}: tau={t:.3f} samples ({s:.3f} s at {fs_hz:g} Hz)"
        + ("  [GRID BOUNDARY]" if flag else "")
        for name, t, s, flag in zip(names, tau, tau_seconds, boundary, strict=True)
    ]
    return DecayFit(
        tau_samples=tau,
        tau_seconds=tau_seconds,
        sse=sse,
        at_grid_boundary=boundary,
        summary="damped persistence decay constants: " + "; ".join(parts),
    )


@register_model("damped_persistence")
class DampedPersistence(BaseForecaster):
    """Decay from the last observed value toward the window mean."""

    FIT_KIND = "closed_form"

    def __init__(
        self,
        lookback: int,
        max_horizon: int,
        n_input_channels: int,
        n_target_channels: int,
        tau_samples: FloatArray | None = None,
    ) -> None:
        """Initialise, optionally with pre-fitted decay constants."""
        super().__init__(lookback, max_horizon, n_input_channels, n_target_channels)
        self.register_buffer("factors", torch.zeros(max_horizon, n_target_channels))
        self.register_buffer("tau", torch.zeros(n_target_channels, dtype=torch.float64))
        self._fitted = False
        if tau_samples is not None:
            self.set_tau(tau_samples)

    def set_tau(self, tau_samples: FloatArray) -> None:
        """Install fitted decay constants."""
        tau = np.asarray(tau_samples, dtype=np.float64)
        if tau.shape != (self.n_target_channels,):
            raise ValueError(
                f"tau_samples has shape {tau.shape}, expected ({self.n_target_channels},)"
            )
        factors = decay_factors(tau, self.max_horizon)
        self.factors = torch.from_numpy(factors).to(dtype=torch.float32)
        self.tau = torch.from_numpy(tau.copy())
        self._fitted = True

    @property
    def n_fitted_parameters(self) -> int:
        """One decay constant per target channel."""
        return self.n_target_channels if self._fitted else 0

    def _predict(self, x: Tensor) -> Tensor:
        """Forecast an exponential decay toward the per-window mean."""
        if not self._fitted:
            raise RuntimeError("DampedPersistence has no decay constants")
        last = x[:, -1:, : self.n_target_channels]
        return last * self.factors.to(dtype=x.dtype)[None, :, :]
