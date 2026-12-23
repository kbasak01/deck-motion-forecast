"""Score trained models on trajectories from another simulator."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from dmf.data.normalize import NormStats, apply_norm, demean_window, invert_norm, is_train_partition
from dmf.data.windows import WindowSpec, make_windows
from dmf.eval.metrics import METRIC_COLUMNS, per_dof_horizon_metrics
from dmf.models.base import BaseForecaster, ForecastModel
from dmf.models.heads import PredictiveDistribution, point_view, quantile_fan
from dmf.typedefs import FloatArray

__all__ = [
    "EXTERNAL_COLUMNS",
    "MAX_PLAUSIBLE_ANGLE_DEG",
    "assert_corpus_units",
    "evaluate_trajectories",
    "record_labels",
]

EXTERNAL_COLUMNS: tuple[str, ...] = ("model", "record", *METRIC_COLUMNS, "n_records")

# Attitude records that never exceed this many radians are taken to be in radians, not degrees.
MAX_PLAUSIBLE_ANGLE_DEG: float = 90.0

# Channels in degrees or degrees per second.
_ANGULAR_CHANNELS: frozenset[str] = frozenset(
    {"roll", "pitch", "yaw", "roll_rate", "pitch_rate", "yaw_rate"}
)


def record_labels(frames: Sequence[pd.DataFrame]) -> tuple[str, ...]:
    """Derive a stable label for each external record."""
    if not frames:
        raise ValueError("frames is empty; there is no trajectory to evaluate")
    labels = tuple(
        str(frame.attrs.get("record", f"record_{i:03d}")) for i, frame in enumerate(frames)
    )
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(f"record labels {duplicates} are not unique")
    return labels


def assert_corpus_units(frames: Sequence[pd.DataFrame], channels: Sequence[str]) -> None:
    """Refuse external records whose angles look like radians."""
    angular = [c for c in channels if c in _ANGULAR_CHANNELS]
    radians_bound = MAX_PLAUSIBLE_ANGLE_DEG / 57.29577951308232
    for label, frame in zip(record_labels(frames), frames, strict=True):
        missing = [c for c in channels if c not in frame.columns]
        if missing:
            raise ValueError(f"record {label!r} is missing channel(s) {missing}")
        values = frame[list(channels)].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"record {label!r} carries non-finite samples")
        if not angular:
            continue
        peak = float(np.abs(frame[angular].to_numpy(dtype=np.float64)).max())
        if peak <= radians_bound:
            raise ValueError(
                f"record {label!r} has a peak angular magnitude of {peak:.4f} over {angular}, "
                "which is within the radian range: corpus units are DEGREES"
            )


def _check_stats_provenance(stats: NormStats) -> None:
    """Refuse normalisation statistics that were not fitted on a training split."""
    if not is_train_partition(stats.fitted_on):
        raise ValueError(
            "refusing to score an external trajectory with statistics labelled "
            f"{stats.fitted_on!r}: the scale must come from the CORPUS TRAINING SPLIT the "
            "checkpoint was fitted under"
        )


def _check_channels(
    stats: NormStats, input_channels: Sequence[str], target_dofs: Sequence[str]
) -> tuple[NormStats, NormStats, list[int]]:
    """Validate the channel selection and slice the statistics to it."""
    inputs = tuple(input_channels)
    targets = tuple(target_dofs)
    if not inputs or not targets:
        raise ValueError("input_channels and target_dofs must both be non-empty")
    for name, names in (("input_channels", inputs), ("target_dofs", targets)):
        if len(set(names)) != len(names):
            raise ValueError(f"{name} has duplicate entries: {list(names)}")
    if inputs[: len(targets)] != targets:
        raise ValueError(
            f"target_dofs {list(targets)} must be a prefix of input_channels {list(inputs)}"
        )
    return stats.subset(inputs), stats.subset(targets), [inputs.index(c) for c in targets]


def _as_point_model(name: str, model: ForecastModel) -> ForecastModel:
    """View a model as a rank-3 point forecaster, as the corpus runner does."""
    head_kind = getattr(model, "head_kind", None)
    if head_kind is None or head_kind == "point":
        return model
    if not isinstance(model, BaseForecaster):
        raise ValueError(
            f"model {name!r} declares head_kind {head_kind!r} but is not a BaseForecaster, "
            f"so its point projection cannot be taken the way the corpus tables take it"
        )
    return cast(ForecastModel, point_view(model))


def _reduce_to_point(name: str, raw: Tensor) -> Tensor:
    """Reduce a model output to a point forecast, tolerating an undeclared quantile fan."""
    if raw.ndim == 3:
        return raw
    if raw.ndim != 4:
        raise ValueError(f"model {name!r} returned rank {raw.ndim} output {tuple(raw.shape)}")
    levels = quantile_fan(int(raw.shape[-1]))
    return PredictiveDistribution(raw, "quantile", levels).point()


def _record_series(
    frame: pd.DataFrame, label: str, channels: Sequence[str], spec: WindowSpec
) -> FloatArray:
    """Project one external record onto the model's input channels."""
    missing = [c for c in channels if c not in frame.columns]
    if missing:
        raise ValueError(f"record {label!r} is missing channel(s) {missing}")
    series = frame[list(channels)].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(series)):
        raise ValueError(f"record {label!r} carries non-finite samples in {list(channels)}")
    if series.shape[0] < spec.total_length:
        raise ValueError(
            f"record {label!r} has {series.shape[0]} samples, fewer than the "
            f"{spec.total_length} one window needs (lookback {spec.lookback} + max horizon "
            f"{spec.max_horizon})"
        )
    return series


@contextmanager
def _eval_mode(models: Mapping[str, ForecastModel], device: str) -> Iterator[None]:
    """Put every `nn.Module` in `models` on `device` in eval mode, then restore it."""
    previous: dict[str, bool] = {}
    torch_device = torch.device(device)
    for name, model in models.items():
        if isinstance(model, nn.Module):
            previous[name] = model.training
            model.to(torch_device)
            model.eval()
    try:
        yield
    finally:
        for name, was_training in previous.items():
            module = models[name]
            if isinstance(module, nn.Module) and was_training:
                module.train()


def _prepare_windows(
    series: FloatArray, spec: WindowSpec, input_stats: NormStats, target_index: Sequence[int]
) -> tuple[Tensor, Tensor, FloatArray]:
    """Cut and normalise one record's windows, exactly as the dataset does."""
    index = list(target_index)
    x_raw, y_raw = make_windows(series, spec)
    x_centred, mean = demean_window(torch.from_numpy(np.ascontiguousarray(x_raw)))
    x_norm = apply_norm(x_centred, input_stats).to(torch.float32)
    window_mean = mean[:, :, index].to(torch.float32)
    target = np.ascontiguousarray(y_raw[:, :, index], dtype=np.float32).astype(np.float64)
    return x_norm, window_mean, target


def _forecast_record(
    models: Mapping[str, ForecastModel],
    x_norm: Tensor,
    window_mean: Tensor,
    target_stats: NormStats,
    *,
    device: str,
    batch_size: int,
    n_targets: int,
    max_horizon: int,
) -> dict[str, FloatArray]:
    """Run every model over one record's windows and map the output to corpus units."""
    n_windows = int(x_norm.shape[0])
    torch_device = torch.device(device)
    point_models = {name: _as_point_model(name, model) for name, model in models.items()}
    out: dict[str, FloatArray] = {
        name: np.empty((n_windows, max_horizon, n_targets), dtype=np.float64)
        for name in point_models
    }
    with _eval_mode(point_models, device), torch.no_grad():
        for start in range(0, n_windows, batch_size):
            stop = min(start + batch_size, n_windows)
            inputs = x_norm[start:stop].to(torch_device)
            mean = window_mean[start:stop].double()
            for name, model in point_models.items():
                raw = _reduce_to_point(name, model.forward(inputs))
                if tuple(raw.shape) != (stop - start, max_horizon, n_targets):
                    raise ValueError(
                        f"model {name!r} returned shape {tuple(raw.shape)}, expected "
                        f"({stop - start}, {max_horizon}, {n_targets})"
                    )
                pred = invert_norm(raw.detach().to("cpu", torch.float64), target_stats, mean)
                out[name][start:stop] = pred.numpy()
    return out


def evaluate_trajectories(
    models: Mapping[str, ForecastModel],
    frames: Sequence[pd.DataFrame],
    *,
    stats: NormStats,
    spec: WindowSpec,
    input_channels: Sequence[str],
    target_dofs: Sequence[str],
    horizons: tuple[int, ...],
    fs_hz: float,
    persistence_key: str = "persistence",
    device: str = "cpu",
    batch_size: int = 4096,
) -> pd.DataFrame:
    """Score trained models on externally supplied trajectories."""
    if not models:
        raise ValueError("models is empty; there is nothing to evaluate")
    if persistence_key not in models:
        raise ValueError(
            f"persistence_key {persistence_key!r} is not among the models {sorted(models)}"
        )
    _check_stats_provenance(stats)
    if fs_hz <= 0.0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")
    input_stats, target_stats, target_index = _check_channels(stats, input_channels, target_dofs)
    labels = record_labels(frames)
    dof_names = tuple(target_dofs)
    max_horizon = spec.max_horizon

    tables: list[pd.DataFrame] = []
    for label, frame in zip(labels, frames, strict=True):
        series = _record_series(frame, label, input_channels, spec)
        x_norm, window_mean, target = _prepare_windows(series, spec, input_stats, target_index)
        predictions = _forecast_record(
            models,
            x_norm,
            window_mean,
            target_stats,
            device=device,
            batch_size=batch_size,
            n_targets=len(dof_names),
            max_horizon=max_horizon,
        )
        reference = predictions[persistence_key]
        for name, pred in predictions.items():
            table = per_dof_horizon_metrics(
                pred=pred,
                target=target,
                persistence_pred=reference,
                dof_names=dof_names,
                horizons=horizons,
                fs_hz=fs_hz,
            )
            table.insert(0, "record", label)
            table.insert(0, "model", name)
            tables.append(table)

    combined = pd.concat(tables, ignore_index=True)
    combined["n_records"] = len(labels)
    own_skill = combined.loc[combined["model"] == persistence_key, "skill"].to_numpy()
    if not np.all(own_skill == 0.0):
        raise RuntimeError(
            f"the reference model {persistence_key!r} does not score exactly 0.0 against itself on "
            f"the external records (worst |skill| = {np.abs(own_skill).max():.3e})"
        )
    return combined[list(EXTERNAL_COLUMNS)]
