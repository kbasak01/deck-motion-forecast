"""Probabilistic scoring: pinball, CRPS, PICP, interval width, Winkler."""

import numpy as np
import pandas as pd

from dmf.eval.metrics import _horizon_index
from dmf.typedefs import FloatArray

__all__ = [
    "PROBABILISTIC_METRIC_COLUMNS",
    "coverage_terms",
    "crossing_terms",
    "crps_terms",
    "pinball_terms",
    "probabilistic_table_from_sums",
    "width_terms",
    "winkler_terms",
]

# Column order of the per-(DOF, horizon) probabilistic results table.
PROBABILISTIC_METRIC_COLUMNS: tuple[str, ...] = (
    "dof",
    "horizon_samples",
    "horizon_s",
    "n_windows",
    "n_quantiles",
    "alpha",
    "picp",
    "mean_interval_width",
    "winkler",
    "crps",
    "pinball",
    "crossing_rate",
)


def _validated_levels(quantiles: tuple[float, ...], n_levels: int) -> FloatArray:
    """Validate quantile levels against the fan they label."""
    if not quantiles:
        raise ValueError("quantiles must be non-empty")
    if len(quantiles) != n_levels:
        raise ValueError(
            f"quantiles has length {len(quantiles)} but the fan has {n_levels} levels on "
            f"its last axis"
        )
    levels = np.asarray(quantiles, dtype=np.float64)
    if np.any(levels <= 0.0) or np.any(levels >= 1.0):
        raise ValueError(f"quantile levels must lie in (0, 1), got {list(quantiles)}")
    if np.any(np.diff(levels) <= 0.0):
        raise ValueError(f"quantile levels must be strictly ascending, got {list(quantiles)}")
    return levels


def _validated_fan(pred_quantiles: FloatArray, target: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Validate a quantile fan against its targets."""
    fan = np.asarray(pred_quantiles, dtype=np.float64)
    truth = np.asarray(target, dtype=np.float64)
    if fan.ndim != 4:
        raise ValueError(f"pred_quantiles must have shape (N, H, C, Q), got {fan.shape}")
    if truth.shape != fan.shape[:3]:
        raise ValueError(
            f"pred_quantiles {fan.shape} and target {truth.shape} disagree: the leading axes "
            f"of the fan must be the (N, H, C) of the targets it is scored against"
        )
    if fan.size == 0:
        raise ValueError("cannot score an empty window set")
    return fan, truth


def _validated_interval(
    lower: FloatArray, upper: FloatArray, target: FloatArray | None = None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate an interval, and optionally the targets it is scored against."""
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if lo.shape != hi.shape:
        raise ValueError(f"lower has shape {lo.shape} but upper has shape {hi.shape}")
    if lo.size == 0:
        raise ValueError("cannot score an empty window set")
    truth = np.zeros((0,), dtype=np.float64) if target is None else np.asarray(target, np.float64)
    if target is not None and truth.shape != lo.shape:
        raise ValueError(f"target has shape {truth.shape} but the interval has shape {lo.shape}")
    return lo, hi, truth


def _reject_crossed(lower: FloatArray, upper: FloatArray) -> None:
    """Refuse an interval whose lower bound exceeds its upper bound."""
    crossed = lower > upper
    if bool(np.any(crossed)):
        worst = float(np.max(lower - upper))
        raise ValueError(
            f"{int(np.count_nonzero(crossed))} of {lower.size} interval endpoints are crossed "
            f"(worst lower - upper = {worst:.6g} corpus units)"
        )


def pinball_terms(
    pred_quantiles: FloatArray, target: FloatArray, quantiles: tuple[float, ...]
) -> FloatArray:
    """Compute the per-element, per-level pinball loss."""
    fan, truth = _validated_fan(pred_quantiles, target)
    levels = _validated_levels(quantiles, fan.shape[-1])
    error = truth[..., np.newaxis] - fan
    return np.asarray(np.maximum(levels * error, (levels - 1.0) * error), dtype=np.float64)


def crps_terms(
    pred_quantiles: FloatArray, target: FloatArray, quantiles: tuple[float, ...]
) -> FloatArray:
    """Compute the per-element approximate CRPS of a quantile fan."""
    return np.asarray(2.0 * pinball_terms(pred_quantiles, target, quantiles).mean(axis=-1))


def coverage_terms(lower: FloatArray, upper: FloatArray, target: FloatArray) -> FloatArray:
    """Compute the per-element coverage indicator of a prediction interval."""
    lo, hi, truth = _validated_interval(lower, upper, target)
    _reject_crossed(lo, hi)
    return np.asarray((truth >= lo) & (truth <= hi), dtype=np.float64)


def width_terms(lower: FloatArray, upper: FloatArray) -> FloatArray:
    """Compute the per-element width of a prediction interval."""
    lo, hi, _ = _validated_interval(lower, upper)
    return np.asarray(hi - lo, dtype=np.float64)


def winkler_terms(
    lower: FloatArray, upper: FloatArray, target: FloatArray, alpha: float = 0.1
) -> FloatArray:
    """Compute the per-element Winkler interval score."""
    lo, hi, truth = _validated_interval(lower, upper, target)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    penalty = (2.0 / alpha) * (np.maximum(lo - truth, 0.0) + np.maximum(truth - hi, 0.0))
    return np.asarray((hi - lo) + penalty, dtype=np.float64)


def crossing_terms(pred_quantiles: FloatArray) -> FloatArray:
    """Flag fan elements that were non-monotone before post-hoc sorting."""
    fan = np.asarray(pred_quantiles, dtype=np.float64)
    if fan.ndim != 4:
        raise ValueError(f"pred_quantiles must have shape (N, H, C, Q), got {fan.shape}")
    if fan.size == 0:
        raise ValueError("cannot score an empty window set")
    inverted = fan[..., 1:] < fan[..., :-1]
    return np.asarray(np.any(inverted, axis=-1), dtype=np.float64)


def _reduced_over_keys(
    name: str, values: FloatArray, reference_shape: tuple[int, ...]
) -> FloatArray:
    """Sum a per-realization accumulator over its realization axis."""
    array = np.asarray(values, dtype=np.float64)
    if array.shape != reference_shape:
        raise ValueError(
            f"{name} has shape {array.shape} but the accumulators must all be {reference_shape} = "
            "(n_keys, H, C)"
        )
    return np.asarray(array.sum(axis=0), dtype=np.float64)


def _reject_negative(name: str, values: FloatArray, note: str) -> None:
    """Refuse a reported quantity that cannot be negative by construction."""
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError(f"{name} is negative or non-finite at a reported cell: {note}")


def probabilistic_table_from_sums(
    n_covered: FloatArray,
    width_sum: FloatArray,
    winkler_sum: FloatArray,
    crps_sum: FloatArray,
    pinball_sum: FloatArray,
    crossing_count: FloatArray,
    n: int,
    dof_names: tuple[str, ...],
    horizons: tuple[int, ...],
    fs_hz: float,
    alpha: float = 0.1,
) -> pd.DataFrame:
    """Build the probabilistic results table from streamed per-realization sums."""
    covered = np.asarray(n_covered, dtype=np.float64)
    if covered.ndim != 3:
        raise ValueError(f"n_covered must have shape (n_keys, H, C), got {covered.shape}")
    shape = (covered.shape[0], covered.shape[1], covered.shape[2])
    fan_sum = np.asarray(pinball_sum, dtype=np.float64)
    if fan_sum.ndim != 4 or fan_sum.shape[:3] != shape:
        raise ValueError(
            f"pinball_sum must have shape (n_keys, H, C, Q) extending {shape}, got {fan_sum.shape}"
        )
    if covered.shape[2] != len(dof_names):
        raise ValueError(
            f"sums cover {covered.shape[2]} channels but {len(dof_names)} DOF names were "
            f"given: {list(dof_names)}"
        )
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    if fs_hz <= 0.0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")

    total_covered = covered.sum(axis=0)
    total_width = _reduced_over_keys("width_sum", width_sum, shape)
    total_winkler = _reduced_over_keys("winkler_sum", winkler_sum, shape)
    total_crps = _reduced_over_keys("crps_sum", crps_sum, shape)
    total_crossing = _reduced_over_keys("crossing_count", crossing_count, shape)
    n_levels = int(fan_sum.shape[3])
    total_pinball = fan_sum.sum(axis=0)

    index = _horizon_index(horizons, shape[1])
    picp_grid = total_covered[index, :] / n
    width_grid = total_width[index, :] / n
    winkler_grid = total_winkler[index, :] / n
    crps_grid = total_crps[index, :] / n
    pinball_grid = total_pinball[index, :, :].sum(axis=-1) / (n * n_levels)
    crossing_grid = total_crossing[index, :] / n
    if not np.all(np.isfinite(picp_grid)) or np.any(picp_grid < 0.0) or np.any(picp_grid > 1.0):
        raise ValueError(
            f"picp falls outside [0, 1] at a reported cell (min {np.nanmin(picp_grid):.6g}, max "
            f"{np.nanmax(picp_grid):.6g})"
        )
    if (
        not np.all(np.isfinite(crossing_grid))
        or np.any(crossing_grid < 0.0)
        or np.any(crossing_grid > 1.0)
    ):
        raise ValueError(
            "crossing_rate falls outside [0, 1] at a reported cell (min "
            f"{np.nanmin(crossing_grid):.6g}, max {np.nanmax(crossing_grid):.6g})"
        )
    _reject_negative(
        "mean_interval_width",
        width_grid,
        "the interval endpoints are crossed on average",
    )
    _reject_negative("winkler", winkler_grid, "the Winkler score is a width plus a penalty")
    _reject_negative("crps", crps_grid, "the pinball loss it integrates is non-negative")
    _reject_negative("pinball", pinball_grid, "the pinball loss is non-negative")

    rows: list[dict[str, object]] = []
    for channel, name in enumerate(dof_names):
        for position, horizon in enumerate(horizons):
            rows.append(
                {
                    "dof": name,
                    "horizon_samples": int(horizon),
                    "horizon_s": float(horizon) / fs_hz,
                    "n_windows": int(n),
                    "n_quantiles": n_levels,
                    "alpha": float(alpha),
                    "picp": float(picp_grid[position, channel]),
                    "mean_interval_width": float(width_grid[position, channel]),
                    "winkler": float(winkler_grid[position, channel]),
                    "crps": float(crps_grid[position, channel]),
                    "pinball": float(pinball_grid[position, channel]),
                    "crossing_rate": float(crossing_grid[position, channel]),
                }
            )
    return pd.DataFrame(rows, columns=list(PROBABILISTIC_METRIC_COLUMNS))
