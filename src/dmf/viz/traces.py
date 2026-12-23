"""Extract the forecast traces behind the interval figure."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch

from dmf.config import ExperimentConfig
from dmf.data.dataset import DeckMotionDataset
from dmf.data.splits import RealizationKey, Split, build_split, load_manifest
from dmf.data.windows import window_spec_from_config
from dmf.models.heads import PredictiveDistribution
from dmf.train.closed_form import TrainingMoments
from dmf.train.experiment import load_or_fit
from dmf.typedefs import FloatArray

__all__ = [
    "TRACE_ALPHA",
    "TRACE_CELL",
    "TRACE_DOF",
    "TRACE_HORIZON_S",
    "TRACE_MODELS",
    "TRACE_SPAN_S",
    "ForecastTrace",
    "extract_trace",
    "load_traces",
    "save_traces",
]

# The grid cell the figure is drawn at, as `(sea state, heading, speed, vessel)`.
TRACE_CELL: tuple[str, float, float, str] = ("SS5", 90.0, 12.0, "frigate")

TRACE_DOF: str = "roll"

# Lead time drawn, seconds.
TRACE_HORIZON_S: float = 3.0

# Nominal miscoverage: 90% intervals.
TRACE_ALPHA: float = 0.1

# Seconds of forecast drawn.
TRACE_SPAN_S: float = 60.0

TRACE_MODELS: tuple[str, ...] = ("dlinear_quantile", "tcn_quantile")


@dataclass(frozen=True)
class ForecastTrace:
    """One model's forecast of one channel at one lead time, over a contiguous span."""

    model: str
    regime: str
    seed: int
    cell: str
    dof: str
    horizon_s: float
    t_s: FloatArray
    truth: FloatArray
    median: FloatArray
    lower: FloatArray
    upper: FloatArray
    persistence: FloatArray


def _cell_realization(dataset: DeckMotionDataset, cell: tuple[str, float, float, str]) -> int:
    """Return the index of the first test realization in the requested grid cell."""
    keys: Sequence[RealizationKey] = dataset.realization_keys
    for index, key in enumerate(keys):
        if (key[0], float(key[1]), float(key[2]), key[3]) == (cell[0], cell[1], cell[2], cell[3]):
            return index
    raise ValueError(
        f"no realization in cell {cell} in the {dataset.partition!r} partition of regime "
        f"{dataset.regime!r}"
    )


def extract_trace(
    cfg: ExperimentConfig,
    *,
    corpus_root: Path,
    checkpoint_root: Path,
    regime: str,
    model_labels: Sequence[str],
    cell: tuple[str, float, float, str] = TRACE_CELL,
    dof: str = TRACE_DOF,
    horizon_s: float = TRACE_HORIZON_S,
    span_s: float = TRACE_SPAN_S,
    alpha: float = TRACE_ALPHA,
    seed: int = 0,
    device: str = "cpu",
) -> list[ForecastTrace]:
    """Forecast one test realization of a grid cell with each model."""
    spec = window_spec_from_config(cfg.data)
    fs_hz = cfg.data.fs_hz
    horizon_samples = int(round(horizon_s * fs_hz))
    if horizon_samples not in spec.horizons:
        raise ValueError(
            f"{horizon_s} s is {horizon_samples} samples at {fs_hz} Hz, which is not a "
            f"configured horizon {spec.horizons}"
        )

    by_label = {model.label: model for model in cfg.models}
    missing = [label for label in model_labels if label not in by_label]
    if missing:
        raise ValueError(f"models {missing} are not in experiment {cfg.name!r}")

    split: Split = build_split(load_manifest(corpus_root), regime)  # type: ignore[arg-type]
    train = DeckMotionDataset(corpus_root, split, "train", cfg.data, spec)
    val = DeckMotionDataset(corpus_root, split, "val", cfg.data, spec, stats=train.norm_stats)
    test = DeckMotionDataset(corpus_root, split, "test", cfg.data, spec, stats=train.norm_stats)

    targets = test.target_columns
    if dof not in targets:
        raise ValueError(f"{dof!r} is not a target channel; targets are {targets}")
    channel = targets.index(dof)

    realization = _cell_realization(test, cell)
    per_realization = len(test) // len(test.realization_keys)
    n_windows = min(int(round(span_s * fs_hz / spec.stride)), per_realization)
    indices = [realization * per_realization + offset for offset in range(n_windows)]

    x = torch.stack([test[i][0] for i in indices])
    y = torch.stack([test[i][1] for i in indices]).double()
    window_mean = torch.stack([test[i][2] for i in indices]).double()

    scale_all = test.norm_stats.subset(targets).scale
    scale = torch.as_tensor(scale_all, dtype=torch.float64).reshape(1, 1, len(targets))

    # The forecast origin is the last lookback sample; persistence is its value, held. x is
    # de-meaned and scaled, so it is mapped back the same way the distribution is.
    origin_value = (
        x[:, -1, channel].double() * float(scale_all[channel]) + window_mean[:, 0, channel]
    )
    start_samples = np.array([test.describe_window(i)[1] for i in indices], dtype=np.float64)
    t_s = (start_samples + spec.lookback - 1 + horizon_samples) / fs_hz

    holder: dict[str, TrainingMoments] = {}
    traces: list[ForecastTrace] = []
    for label in model_labels:
        records = load_or_fit(
            by_label[label],
            spec=spec,
            train=train,
            val=val,
            experiment=cfg,
            moments_holder=holder,
            device=device,
            checkpoint_dir=checkpoint_root / cfg.name / regime,
        )
        record = next((r for r in records if r.seed == seed), None)
        if record is None:
            raise ValueError(f"no seed {seed} run for {label!r}; got {[r.seed for r in records]}")
        model = record.model
        with torch.no_grad():
            raw = model.forward(x.to(device)).detach().to("cpu", torch.float64)
        distribution = PredictiveDistribution(raw, model.head_kind, model.quantile_levels).affine(
            scale, window_mean
        )
        lower_t, upper_t = distribution.interval(alpha)
        median_t = distribution.quantiles_at((0.5,))[..., 0]
        step = horizon_samples - 1
        traces.append(
            ForecastTrace(
                model=label,
                regime=regime,
                seed=seed,
                cell="|".join(str(part) for part in cell),
                dof=dof,
                horizon_s=horizon_s,
                t_s=t_s,
                truth=np.asarray(y[:, step, channel].numpy(), dtype=np.float64),
                median=np.asarray(median_t[:, step, channel].numpy(), dtype=np.float64),
                lower=np.asarray(lower_t[:, step, channel].numpy(), dtype=np.float64),
                upper=np.asarray(upper_t[:, step, channel].numpy(), dtype=np.float64),
                persistence=np.asarray(origin_value.numpy(), dtype=np.float64),
            )
        )
    return traces


def save_traces(path: Path, traces: Sequence[ForecastTrace]) -> None:
    """Write traces to a compressed `.npz` so the figure can be re-rendered without a GPU."""
    if not traces:
        raise ValueError("traces must be non-empty")
    payload: dict[str, npt.NDArray[Any]] = {
        "labels": np.array([t.model for t in traces]),
        "regimes": np.array([t.regime for t in traces]),
        "seeds": np.array([t.seed for t in traces], dtype=np.int64),
        "cells": np.array([t.cell for t in traces]),
        "dofs": np.array([t.dof for t in traces]),
        "horizons_s": np.array([t.horizon_s for t in traces], dtype=np.float64),
    }
    for index, trace in enumerate(traces):
        for field in ("t_s", "truth", "median", "lower", "upper", "persistence"):
            payload[f"{field}_{index}"] = np.asarray(getattr(trace, field))
    path.parent.mkdir(parents=True, exist_ok=True)
    cast(Any, np.savez_compressed)(path, **payload)


def load_traces(path: Path) -> list[ForecastTrace]:
    """Read traces written by `save_traces`."""
    with np.load(path, allow_pickle=False) as data:
        labels = [str(v) for v in data["labels"]]
        regimes = [str(v) for v in data["regimes"]]
        seeds = [int(v) for v in data["seeds"]]
        cells = [str(v) for v in data["cells"]]
        dofs = [str(v) for v in data["dofs"]]
        horizons = [float(v) for v in data["horizons_s"]]
        return [
            ForecastTrace(
                model=labels[index],
                regime=regimes[index],
                seed=seeds[index],
                cell=cells[index],
                dof=dofs[index],
                horizon_s=horizons[index],
                t_s=data[f"t_s_{index}"],
                truth=data[f"truth_{index}"],
                median=data[f"median_{index}"],
                lower=data[f"lower_{index}"],
                upper=data[f"upper_{index}"],
                persistence=data[f"persistence_{index}"],
            )
            for index in range(len(labels))
        ]
