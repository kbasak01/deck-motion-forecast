"""Accuracy metrics per (model, regime, DOF, horizon)."""

import numpy as np
import pandas as pd

from dmf.typedefs import FloatArray, IntArray

__all__ = [
    "mae",
    "metrics_table_from_sums",
    "nrmse",
    "per_dof_horizon_metrics",
    "rmse",
    "signal_std",
    "skill_score",
]

# Column order of the core per-(DOF, horizon) results table.
METRIC_COLUMNS: tuple[str, ...] = (
    "dof",
    "horizon_samples",
    "horizon_s",
    "n_windows",
    "rmse",
    "mae",
    "rmse_persistence",
    "skill",
    "signal_std",
    "nrmse",
)


def rmse(
    pred: FloatArray, target: FloatArray, axis: int | tuple[int, ...] | None = None
) -> FloatArray:
    """Compute root mean squared error."""
    if pred.shape != target.shape:
        raise ValueError(f"pred has shape {pred.shape} but target has shape {target.shape}")
    if pred.size == 0:
        raise ValueError("cannot compute RMSE over an empty array")
    squared_error = np.square(np.asarray(pred, dtype=np.float64) - np.asarray(target, np.float64))
    return np.sqrt(squared_error.mean(axis=axis))


def mae(
    pred: FloatArray, target: FloatArray, axis: int | tuple[int, ...] | None = None
) -> FloatArray:
    """Compute mean absolute error."""
    if pred.shape != target.shape:
        raise ValueError(f"pred has shape {pred.shape} but target has shape {target.shape}")
    if pred.size == 0:
        raise ValueError("cannot compute MAE over an empty array")
    absolute_error = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(target, np.float64))
    return np.asarray(absolute_error.mean(axis=axis), dtype=np.float64)


def skill_score(mse_model: FloatArray, mse_persistence: FloatArray) -> FloatArray:
    """Compute skill score against the persistence baseline."""
    model = np.asarray(mse_model, dtype=np.float64)
    reference = np.asarray(mse_persistence, dtype=np.float64)
    if model.shape != reference.shape:
        raise ValueError(
            f"mse_model has shape {model.shape} but mse_persistence has shape {reference.shape}"
        )
    if np.any(reference == 0.0):
        raise ValueError(
            "mse_persistence contains a zero: the skill score is undefined where persistence is "
            "exact"
        )
    return np.asarray(1.0 - model / reference, dtype=np.float64)


def signal_std(sy: FloatArray, syy: FloatArray, n: int | IntArray | FloatArray) -> FloatArray:
    """Compute the population standard deviation of the target signal."""
    sums = np.asarray(sy, dtype=np.float64)
    squares = np.asarray(syy, dtype=np.float64)
    if sums.shape != squares.shape:
        raise ValueError(f"sy has shape {sums.shape} but syy has shape {squares.shape}")
    count = np.asarray(n, dtype=np.float64)
    if np.any(count < 1.0):
        raise ValueError(f"n must be positive, got {n!r}")
    mean = sums / count
    variance = squares / count - mean * mean
    if not np.all(np.isfinite(variance)) or np.any(variance <= 0.0):
        raise ValueError(
            "the target signal has zero or non-finite variance at some reported cell, so a "
            "normalised RMSE is undefined there"
        )
    return np.asarray(np.sqrt(variance), dtype=np.float64)


def nrmse(rmse_value: FloatArray, std_value: FloatArray) -> FloatArray:
    """Normalise an RMSE by the standard deviation of the signal it forecasts."""
    numerator = np.asarray(rmse_value, dtype=np.float64)
    denominator = np.asarray(std_value, dtype=np.float64)
    if numerator.shape != denominator.shape:
        raise ValueError(
            f"rmse_value has shape {numerator.shape} but std_value has shape {denominator.shape}"
        )
    if not np.all(np.isfinite(denominator)) or np.any(denominator <= 0.0):
        raise ValueError(
            "signal_std contains a zero or non-finite value: nrmse is undefined where the target "
            "does not vary"
        )
    return np.asarray(numerator / denominator, dtype=np.float64)


def _horizon_index(horizons: tuple[int, ...], max_horizon: int) -> IntArray:
    """Validate the requested horizons and return their zero-based indices."""
    if not horizons:
        raise ValueError("horizons must be non-empty")
    bad = [h for h in horizons if h < 1 or h > max_horizon]
    if bad:
        raise ValueError(f"horizons {bad} are outside [1, {max_horizon}]")
    return np.asarray([h - 1 for h in horizons], dtype=np.int64)


def metrics_table_from_sums(
    sse: FloatArray,
    sae: FloatArray,
    sse_persistence: FloatArray,
    sy: FloatArray,
    syy: FloatArray,
    n: int,
    dof_names: tuple[str, ...],
    horizons: tuple[int, ...],
    fs_hz: float,
) -> pd.DataFrame:
    """Build the core results table from streamed error sums."""
    model_sse = np.asarray(sse, dtype=np.float64)
    model_sae = np.asarray(sae, dtype=np.float64)
    reference_sse = np.asarray(sse_persistence, dtype=np.float64)
    target_sy = np.asarray(sy, dtype=np.float64)
    target_syy = np.asarray(syy, dtype=np.float64)
    if model_sse.ndim != 2:
        raise ValueError(f"sse must have shape (H, C), got {model_sse.shape}")
    if not (
        model_sse.shape
        == model_sae.shape
        == reference_sse.shape
        == target_sy.shape
        == target_syy.shape
    ):
        raise ValueError(
            f"sse {model_sse.shape}, sae {model_sae.shape}, sse_persistence "
            f"{reference_sse.shape}, sy {target_sy.shape} and syy {target_syy.shape} must "
            f"agree"
        )
    if model_sse.shape[1] != len(dof_names):
        raise ValueError(
            f"sums cover {model_sse.shape[1]} channels but {len(dof_names)} DOF names were "
            f"given: {list(dof_names)}"
        )
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    if fs_hz <= 0.0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")
    index = _horizon_index(horizons, model_sse.shape[0])
    skill_grid = skill_score(model_sse[index, :], reference_sse[index, :])
    std_grid = signal_std(target_sy[index, :], target_syy[index, :], n)
    rmse_grid = np.sqrt(model_sse[index, :] / n)
    nrmse_grid = nrmse(rmse_grid, std_grid)

    rows: list[dict[str, object]] = []
    for channel, name in enumerate(dof_names):
        for position, (horizon, step) in enumerate(zip(horizons, index.tolist(), strict=True)):
            cell_reference = float(reference_sse[step, channel])
            rows.append(
                {
                    "dof": name,
                    "horizon_samples": int(horizon),
                    "horizon_s": float(horizon) / fs_hz,
                    "n_windows": int(n),
                    "rmse": float(rmse_grid[position, channel]),
                    "mae": float(model_sae[step, channel] / n),
                    "rmse_persistence": float(np.sqrt(cell_reference / n)),
                    "skill": float(skill_grid[position, channel]),
                    "signal_std": float(std_grid[position, channel]),
                    "nrmse": float(nrmse_grid[position, channel]),
                }
            )
    return pd.DataFrame(rows, columns=list(METRIC_COLUMNS))


def per_dof_horizon_metrics(
    pred: FloatArray,
    target: FloatArray,
    persistence_pred: FloatArray,
    dof_names: tuple[str, ...],
    horizons: tuple[int, ...],
    fs_hz: float,
) -> pd.DataFrame:
    """Build the core results table for one (model, regime) pair."""
    forecast = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(target, dtype=np.float64)
    reference = np.asarray(persistence_pred, dtype=np.float64)
    if forecast.ndim != 3:
        raise ValueError(f"pred must have shape (N, H, C), got {forecast.shape}")
    if not (forecast.shape == truth.shape == reference.shape):
        raise ValueError(
            f"pred {forecast.shape}, target {truth.shape} and persistence_pred {reference.shape} "
            "must agree"
        )
    if forecast.shape[0] == 0:
        raise ValueError("cannot compute metrics over an empty window set")
    error = forecast - truth
    reference_error = reference - truth
    return metrics_table_from_sums(
        sse=np.square(error).sum(axis=0),
        sae=np.abs(error).sum(axis=0),
        sse_persistence=np.square(reference_error).sum(axis=0),
        sy=truth.sum(axis=0),
        syy=np.square(truth).sum(axis=0),
        n=int(forecast.shape[0]),
        dof_names=dof_names,
        horizons=horizons,
        fs_hz=fs_hz,
    )
