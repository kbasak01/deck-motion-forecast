"""Split-conformal calibration of interval heads (width-normalised CQR scores)."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from dmf.data.dataset import DeckMotionDataset, make_dataloader
from dmf.data.normalize import normalize_target
from dmf.models.base import BaseForecaster
from dmf.models.conformal import ConformalInterval
from dmf.models.heads import PredictiveDistribution
from dmf.typedefs import FloatArray, IntArray

__all__ = [
    "CONFORMAL_MAX_WINDOWS",
    "ConformalFit",
    "calibrate_models",
    "conformity_scores",
    "order_statistic_index",
]

# Calibration windows drawn, at a fixed stride over the whole partition.
CONFORMAL_MAX_WINDOWS: int = 25_000

# Smallest calibration half-width, in normalised units, that a conformity score may be divided by.
MIN_HALF_WIDTH: float = 1e-9


@dataclass(frozen=True)
class ConformalFit:
    """One fitted calibration for one model at one regime and seed."""

    gamma: FloatArray
    gamma_realization: FloatArray
    n_windows_total: int
    n_windows_used: int
    n_realizations: int
    window_stride: int
    order_index: int
    alpha: float
    n_degenerate_cells: int
    fitted_on: str
    norm_stats_fitted_on: str
    calibration_time_s: float


def order_statistic_index(n: int, alpha: float) -> int:
    """Return `k` for the `k`-th ascending order statistic of the conformity scores."""
    if n < 1:
        raise ValueError(f"need at least one calibration score, got n={n}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        raise ValueError(
            f"a {1 - alpha:.3g} conformal level needs ceil((n+1)(1-alpha)) = {k} <= n, but n = {n}"
        )
    return k


def conformity_scores(
    distribution: PredictiveDistribution,
    target: Tensor,
    *,
    alpha: float,
) -> tuple[Tensor, Tensor]:
    """Score a batch against its own predictive interval, width-normalised."""
    lower, upper = distribution.interval(alpha)
    median = distribution.point()
    if tuple(target.shape) != tuple(median.shape):
        raise ValueError(f"target has shape {tuple(target.shape)}, expected {tuple(median.shape)}")
    lo_half = (median - lower).clamp_min(MIN_HALF_WIDTH)
    hi_half = (upper - median).clamp_min(MIN_HALF_WIDTH)
    degenerate = ((median - lower) < MIN_HALF_WIDTH) | ((upper - median) < MIN_HALF_WIDTH)
    scores = torch.maximum((median - target) / lo_half, (target - median) / hi_half)
    return scores, degenerate


def calibrate_models(
    models: Mapping[str, BaseForecaster],
    calibration: DeckMotionDataset,
    *,
    alpha: float = 0.1,
    max_windows: int = CONFORMAL_MAX_WINDOWS,
    batch_size: int = 4096,
    num_workers: int = 0,
    device: str = "cpu",
) -> dict[str, tuple[ConformalInterval, ConformalFit]]:
    """Calibrate every model in one streaming pass over the calibration split."""
    if not models:
        raise ValueError("no models to calibrate")
    if calibration.partition != "val":
        raise ValueError(
            "conformal scores must be computed on the validation partition, got "
            f"{calibration.regime}/{calibration.partition}"
        )
    stats = calibration.norm_stats.subset(calibration.target_columns)
    if not stats.fitted_on.endswith("/train"):
        raise ValueError(
            f"calibration must use training-split normalisation statistics, got "
            f"fitted_on={stats.fitted_on!r}"
        )
    for label, model in models.items():
        if model.head_kind == "point":
            raise ValueError(f"{label} carries a point head and has no interval to calibrate")

    started = time.perf_counter()
    n_total = len(calibration)
    stride = max(1, -(-n_total // max_windows))
    loader = make_dataloader(
        calibration, batch_size=batch_size, shuffle=False, num_workers=num_workers, seed=0
    )
    wrapped = {label: ConformalInterval(model).to(device).eval() for label, model in models.items()}

    chunks: dict[str, list[FloatArray]] = {label: [] for label in models}
    degenerate: dict[str, int] = dict.fromkeys(models, 0)
    realization_of: list[IntArray] = []
    position = 0
    per_realization = calibration.windows_per_realization
    with torch.no_grad():
        for x, y, window_mean in loader:
            n = int(x.shape[0])
            # Keep every `stride`-th window of the whole partition.
            offset = (-position) % stride
            global_index = np.arange(position, position + n)
            position += n
            if offset >= n:
                continue
            x_sub = x[offset::stride].to(device)
            y_sub = normalize_target(y[offset::stride], stats, window_mean[offset::stride])
            y_sub = y_sub.to(device)
            realization_of.append(global_index[offset::stride] // max(1, per_realization))
            for label, model in wrapped.items():
                raw = model.base(x_sub)
                dist = PredictiveDistribution(raw, model.head_kind, model.base.quantile_levels)
                scores, degen = conformity_scores(dist, y_sub, alpha=alpha)
                chunks[label].append(scores.double().cpu().numpy())
                degenerate[label] += int(degen.any(dim=0).sum().item())

    realizations = np.concatenate(realization_of, axis=0)
    n_used = int(realizations.size)
    order_index = order_statistic_index(n_used, alpha)

    out: dict[str, tuple[ConformalInterval, ConformalFit]] = {}
    for label, model in wrapped.items():
        stacked: FloatArray = np.concatenate(chunks[label], axis=0)
        gamma: FloatArray = np.partition(stacked, order_index - 1, axis=0)[order_index - 1]
        gamma_real = _realization_level_gamma(stacked, realizations, alpha)
        model.set_gamma(gamma)
        out[label] = (
            model,
            ConformalFit(
                gamma=gamma,
                gamma_realization=gamma_real,
                n_windows_total=n_total,
                n_windows_used=n_used,
                n_realizations=int(np.unique(realizations).size),
                window_stride=stride,
                order_index=order_index,
                alpha=alpha,
                n_degenerate_cells=degenerate[label],
                fitted_on=f"{calibration.regime}/{calibration.partition}",
                norm_stats_fitted_on=stats.fitted_on,
                calibration_time_s=time.perf_counter() - started,
            ),
        )
    return out


def _realization_level_gamma(
    scores: FloatArray, realizations: IntArray, alpha: float
) -> FloatArray:
    """Return the scale obtained when each realization counts as one sample."""
    unique = np.unique(realizations)
    medians = np.stack([np.median(scores[realizations == r], axis=0) for r in unique], axis=0)
    k = order_statistic_index(int(unique.size), alpha)
    picked: FloatArray = np.partition(medians, k - 1, axis=0)[k - 1]
    return picked
