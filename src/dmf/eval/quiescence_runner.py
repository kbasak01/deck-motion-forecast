"""Score the quiescent-window detector over a test partition."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from dmf.config import ObservationMode
from dmf.data.dataset import DeckMotionDataset, make_dataloader, resolve_columns
from dmf.data.normalize import invert_norm
from dmf.data.splits import RealizationKey
from dmf.eval.quiescence import (
    PERMISSIVE,
    STRICT,
    QuiescenceThresholds,
    false_alarms_per_minute,
    lead_times,
    match_onsets,
    precision_recall_f1,
    scorable_onsets,
    sustain_samples,
)
from dmf.eval.runner import _bootstrap_counts, _percentile_interval
from dmf.models.base import ForecastModel
from dmf.models.heads import HeadKind, PredictiveDistribution, n_output_params
from dmf.sim.generate import RealizationSpec, realization_path
from dmf.typedefs import BoolArray, FloatArray, IntArray

__all__ = [
    "ALWAYS_QUIESCENT",
    "CELL_LEVEL",
    "DECISION_CHANNELS",
    "INTERVAL_LEVELS",
    "LEAD_TIME_COLUMNS",
    "QUIESCENCE_BOOTSTRAP_SEED",
    "QUIESCENCE_CI_LEVEL",
    "QUIESCENCE_COLUMNS",
    "QUIESCENCE_N_BOOT",
    "RATE_MATCHED",
    "RULES",
    "SEA_STATE_LEVEL",
    "bootstrap_f1_ci",
    "decision_channel_index",
    "evaluate_quiescence",
    "rate_matched_onsets",
    "summarize_quiescence",
    "sustained_runs",
]

# Reference detector that flags an onset at every decision time.
ALWAYS_QUIESCENT: str = "always_quiescent"

# Chance-level detector: the true number of onsets, at uniformly spaced times.
RATE_MATCHED: str = "rate_matched"


# `group_level` of a row: one (sea state, heading, speed) cell, or a sea-state roll-up.
CELL_LEVEL: str = "cell"
SEA_STATE_LEVEL: str = "sea_state"

# Realization bootstrap behind the F1 intervals.
QUIESCENCE_N_BOOT: int = 1000
QUIESCENCE_CI_LEVEL: float = 0.95
QUIESCENCE_BOOTSTRAP_SEED: int = 0

DECISION_CHANNELS: tuple[str, str, str] = ("roll", "pitch", "heave_rate")

# Quantile levels of the interval rule (central 90% interval).
INTERVAL_LEVELS: tuple[float, float] = (0.05, 0.95)

RULES: tuple[str, ...] = ("point", "interval")

QUIESCENCE_COLUMNS: tuple[str, ...] = (
    "model",
    "regime",
    "observation_mode",
    "threshold_set",
    "rule",
    "group_level",
    "ss",
    # NaN on a sea-state roll-up row.
    "heading_deg",
    "speed_kn",
    "scorable",
    "base_rate",
    "n_true_onsets",
    "n_pred_onsets",
    "n_matched",
    "precision",
    "recall",
    "f1",
    # Bootstrap over realizations, not training seeds.
    "f1_ci_lo",
    "f1_ci_hi",
    "n_boot",
    "ci_level",
    "bootstrap_seed",
    "false_alarms_per_min",
    "lead_p10",
    "lead_p50",
    "lead_p90",
    "n_realizations",
    "duration_s",
    "n_excluded_true",
    "n_excluded_pred",
)

LEAD_TIME_COLUMNS: tuple[str, ...] = (
    "model",
    "regime",
    "threshold_set",
    "rule",
    "ss",
    "heading_deg",
    "speed_kn",
    "vessel",
    "seed",
    "true_onset_sample",
    "flag_sample",
    "lead_s",
)


def _observation_mode(columns: Sequence[str]) -> ObservationMode:
    """Infer the observation mode a set of resolved target columns came from."""
    return "imu" if any(c.endswith("_imu") for c in columns) else "ideal"


def _head_of(model: ForecastModel) -> tuple[HeadKind, tuple[float, ...], int]:
    """Read a model's head metadata without narrowing the accepted type."""
    head: HeadKind = getattr(model, "head_kind", "point")
    levels: tuple[float, ...] = tuple(getattr(model, "quantile_levels", ()))
    width = int(getattr(model, "n_output_params", n_output_params(head, levels)))
    return head, levels, width


def decision_channel_index(target_columns: Sequence[str]) -> tuple[int, int, int]:
    """Locate roll, pitch and heave rate among a dataset's target channels."""
    columns = list(target_columns)
    wanted = resolve_columns(DECISION_CHANNELS, _observation_mode(columns))
    missing = [name for name in wanted if name not in columns]
    if missing:
        raise ValueError(
            f"the quiescence detector thresholds |roll|, |pitch| and |heave_rate|, but {missing} "
            f"are not forecast targets of this dataset (targets are {columns})"
        )
    first, second, third = (columns.index(name) for name in wanted)
    return first, second, third


def sustained_runs(flags: BoolArray, min_run: int) -> tuple[IntArray, IntArray, IntArray]:
    """Find every run of at least `min_run` consecutive True samples, row-wise."""
    if flags.ndim != 2:
        raise ValueError(f"flags must have shape (n_rows, n_steps), got {flags.shape}")
    if min_run < 1:
        raise ValueError(f"min_run must be positive, got {min_run}")
    n_rows, n_steps = flags.shape
    padded = np.zeros((n_rows, n_steps + 2), dtype=np.int8)
    padded[:, 1:-1] = np.asarray(flags, dtype=bool)
    edges = np.diff(padded.astype(np.int16), axis=1)
    start_row, start_col = np.nonzero(edges == 1)
    _, stop_col = np.nonzero(edges == -1)
    # np.nonzero scans row-major, so the i-th start and the i-th stop bound the same run.
    keep = (stop_col - start_col) >= min_run
    return (
        start_row[keep].astype(np.int64),
        start_col[keep].astype(np.int64),
        stop_col[keep].astype(np.int64),
    )


@dataclass
class _DetectorState:
    """Accumulated predicted onsets for one (model, rule, threshold set)."""

    earliest_flag: list[dict[int, int]]
    n_excluded: list[int]


@dataclass(frozen=True)
class _TruthState:
    """The truth side of one threshold set, per realization."""

    onsets: list[IntArray]
    n_excluded: list[int]
    n_quiescent: list[int]
    n_evaluated: list[int]


@dataclass(frozen=True)
class _Geometry:
    """Absolute-time bounds shared by the truth and prediction sides."""

    first_decision: int
    last_covered: int
    horizon: int
    decision_times: IntArray = field(repr=False)


def _geometry(dataset: DeckMotionDataset) -> _Geometry:
    """Derive the shared absolute-time bounds from the dataset's window geometry."""
    spec = dataset.window_spec
    starts = np.asarray(
        [dataset.describe_window(i)[1] for i in range(dataset.windows_per_realization)],
        dtype=np.int64,
    )
    if starts.size > 1 and not np.all(np.diff(starts) > 0):
        raise RuntimeError("window starts are not strictly ascending")
    return _Geometry(
        first_decision=int(starts[0] + spec.lookback - 1),
        last_covered=int(starts[-1] + spec.total_length),
        horizon=spec.max_horizon,
        decision_times=starts + spec.lookback - 1,
    )


def _true_trajectories(dataset: DeckMotionDataset) -> FloatArray:
    """Read the three decision channels of every realization from the corpus."""
    columns = list(resolve_columns(DECISION_CHANNELS, _observation_mode(dataset.target_columns)))
    blocks: list[FloatArray] = []
    for key in dataset.realization_keys:
        ss, heading, speed, vessel, seed = key
        path: Path = dataset.corpus_root / realization_path(
            RealizationSpec(
                seed=seed, sea_state=ss, heading_deg=heading, speed_kn=speed, vessel=vessel
            )
        )
        frame = pd.read_parquet(path, columns=columns)
        blocks.append(frame[columns].to_numpy(dtype=np.float64))
    return np.stack(blocks, axis=0)


def _truth_state(
    trajectories: FloatArray,
    thresholds: QuiescenceThresholds,
    fs_hz: float,
    geometry: _Geometry,
) -> _TruthState:
    """Build the truth side once per realization from the full true trajectory."""
    lower, upper = geometry.first_decision, geometry.last_covered
    minimum = sustain_samples(thresholds.sustain_s, fs_hz)
    limits = np.asarray(
        [thresholds.roll_deg, thresholds.pitch_deg, thresholds.heave_rate_mps],
        dtype=np.float64,
    )
    onsets: list[IntArray] = []
    excluded: list[int] = []
    quiescent: list[int] = []
    evaluated: list[int] = []
    for series in trajectories:
        with np.errstate(invalid="ignore"):
            instantaneous = np.all(np.abs(series[:upper, :]) <= limits[None, :], axis=1)
        mask = np.zeros(instantaneous.shape, dtype=np.bool_)
        rows, starts, stops = sustained_runs(instantaneous[None, :], minimum)
        del rows
        for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
            mask[start:stop] = True
        found, dropped = scorable_onsets(mask, first_decision_idx=lower)
        onsets.append(found)
        excluded.append(dropped)
        # The base rate describes the span the F1 is about, not the whole record.
        quiescent.append(int(np.count_nonzero(mask[lower + 1 :])))
        evaluated.append(int(mask.size - lower - 1))
    return _TruthState(onsets, excluded, quiescent, evaluated)


def _record_onsets(
    state: _DetectorState,
    flags: BoolArray,
    decision_times: IntArray,
    realization_index: IntArray,
    min_run: int,
    geometry: _Geometry,
) -> None:
    """Fold one batch of thresholded forecast trajectories into the predicted onsets."""
    rows, starts, _ = sustained_runs(flags, min_run)
    # A run starting at forecast index 0 means the deck was already inside limits at the decision
    # boundary: this trajectory witnessed no onset.
    interior = starts > 0
    rows, starts = rows[interior], starts[interior]
    if rows.size == 0:
        return
    flagged_at = decision_times[rows]
    absolute = flagged_at + 1 + starts
    realizations = realization_index[rows]
    in_span = (absolute > geometry.first_decision) & (absolute < geometry.last_covered)
    for realization in np.unique(realizations[~in_span]).tolist():
        state.n_excluded[int(realization)] += int(
            np.count_nonzero(realizations[~in_span] == realization)
        )
    for realization, onset, flag in zip(
        realizations[in_span].tolist(),
        absolute[in_span].tolist(),
        flagged_at[in_span].tolist(),
        strict=True,
    ):
        # Windows come in ascending start order, so setdefault keeps the earliest flag.
        state.earliest_flag[realization].setdefault(onset, flag)


def _fold(
    state: _DetectorState,
    values: FloatArray,
    channels: tuple[int, int, int],
    thresholds: QuiescenceThresholds,
    decision_times: IntArray,
    realization_index: IntArray,
    fs_hz: float,
    geometry: _Geometry,
) -> None:
    """Threshold one batch of forecast trajectories and record their onsets."""
    roll_c, pitch_c, rate_c = channels
    flags = (
        (np.abs(values[:, :, roll_c]) <= thresholds.roll_deg)
        & (np.abs(values[:, :, pitch_c]) <= thresholds.pitch_deg)
        & (np.abs(values[:, :, rate_c]) <= thresholds.heave_rate_mps)
    )
    _record_onsets(
        state,
        flags,
        decision_times,
        realization_index,
        sustain_samples(thresholds.sustain_s, fs_hz),
        geometry,
    )


def _fold_always_quiescent(state: _DetectorState, geometry: _Geometry, n_keys: int) -> None:
    """Record an onset at every decision time."""
    onsets = geometry.decision_times + 1
    in_span = (onsets > geometry.first_decision) & (onsets < geometry.last_covered)
    kept = onsets[in_span]
    flags = geometry.decision_times[in_span]
    dropped = int(np.count_nonzero(~in_span))
    for realization in range(n_keys):
        state.n_excluded[realization] += dropped
        mapping = state.earliest_flag[realization]
        for onset, flag in zip(kept.tolist(), flags.tolist(), strict=True):
            mapping.setdefault(onset, flag)


def bootstrap_f1_ci(
    n_matched: IntArray,
    n_predicted: IntArray,
    n_true: IntArray,
    *,
    n_boot: int = QUIESCENCE_N_BOOT,
    ci_level: float = QUIESCENCE_CI_LEVEL,
    seed: int = QUIESCENCE_BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Bootstrap an F1 confidence interval by resampling whole realizations."""
    if not (n_matched.shape == n_predicted.shape == n_true.shape):
        raise ValueError(
            f"the per-realization counts must have equal length, got {n_matched.shape}, "
            f"{n_predicted.shape} and {n_true.shape}"
        )
    if n_boot < 1:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if not 0.0 < ci_level < 1.0:
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    n_units = int(n_matched.size)
    if n_units == 0 or int(n_true.sum()) == 0:
        return float("nan"), float("nan")
    counts = _bootstrap_counts(n_units, n_boot, seed)
    numerator = 2.0 * (counts @ n_matched.astype(np.float64))
    denominator = (counts @ n_predicted.astype(np.float64)) + (counts @ n_true.astype(np.float64))
    draws = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0.0)
    lo, hi = _percentile_interval(draws.reshape(n_boot, 1), ci_level=ci_level, shape=(1, 1))
    return float(lo.reshape(-1)[0]), float(hi.reshape(-1)[0])


@dataclass(frozen=True)
class _GroupCounts:
    """The per-realization counts one reported row is formed from."""

    n_true: IntArray
    n_pred: IntArray
    n_matched: IntArray
    n_excluded_true: IntArray
    n_excluded_pred: IntArray
    quiescent: IntArray
    evaluated: IntArray
    leads: FloatArray


def _row(
    *,
    model: str,
    regime: str,
    observation_mode: str,
    thresholds: QuiescenceThresholds,
    rule: str,
    group_level: str,
    sea_state: str,
    heading_deg: float,
    speed_kn: float,
    counts: _GroupCounts,
    fs_hz: float,
    n_boot: int,
    ci_level: float,
    bootstrap_seed: int,
) -> dict[str, object]:
    """Form one reported row from a group's per-realization counts."""
    n_true = int(counts.n_true.sum())
    n_pred = int(counts.n_pred.sum())
    n_matched = int(counts.n_matched.sum())
    evaluated = int(counts.evaluated.sum())
    duration_s = evaluated / fs_hz
    scorable = n_true > 0
    precision, recall, f1 = precision_recall_f1(n_matched, n_pred, n_true)
    lo, hi = bootstrap_f1_ci(
        counts.n_matched,
        counts.n_pred,
        counts.n_true,
        n_boot=n_boot,
        ci_level=ci_level,
        seed=bootstrap_seed,
    )
    return {
        "model": model,
        "regime": regime,
        "observation_mode": observation_mode,
        "threshold_set": thresholds.name,
        "rule": rule,
        "group_level": group_level,
        "ss": sea_state,
        "heading_deg": heading_deg,
        "speed_kn": speed_kn,
        "scorable": scorable,
        "base_rate": (int(counts.quiescent.sum()) / evaluated) if evaluated else 0.0,
        "n_true_onsets": n_true,
        "n_pred_onsets": n_pred,
        "n_matched": n_matched,
        "precision": precision if scorable else float("nan"),
        "recall": recall if scorable else float("nan"),
        "f1": f1 if scorable else float("nan"),
        "f1_ci_lo": lo if scorable else float("nan"),
        "f1_ci_hi": hi if scorable else float("nan"),
        "n_boot": n_boot,
        "ci_level": ci_level,
        "bootstrap_seed": bootstrap_seed,
        "false_alarms_per_min": false_alarms_per_minute(n_pred - n_matched, duration_s),
        "lead_p10": _quantile(counts.leads, 0.10),
        "lead_p50": _quantile(counts.leads, 0.50),
        "lead_p90": _quantile(counts.leads, 0.90),
        "n_realizations": int(counts.n_true.size),
        "duration_s": duration_s,
        "n_excluded_true": int(counts.n_excluded_true.sum()),
        "n_excluded_pred": int(counts.n_excluded_pred.sum()),
    }


def rate_matched_onsets(n_onsets: int, first: int, last: int) -> tuple[IntArray, IntArray]:
    """Place `n_onsets` onsets uniformly across a span, with no RNG at all."""
    if n_onsets < 0:
        raise ValueError(f"n_onsets must be non-negative, got {n_onsets}")
    empty = np.zeros(0, dtype=np.int64)
    span = last - first - 1
    if n_onsets == 0 or span < n_onsets:
        return empty, empty
    offsets = (np.arange(n_onsets, dtype=np.float64) + 0.5) * (span / n_onsets)
    onsets = np.unique((first + 1 + np.floor(offsets)).astype(np.int64))
    onsets = onsets[(onsets > first) & (onsets < last)]
    return onsets, (onsets - 1).astype(np.int64)


def _fold_rate_matched(
    state: _DetectorState, geometry: _Geometry, truth: _TruthState, n_keys: int
) -> None:
    """Record the chance-level detector's onsets, one realization at a time."""
    for realization in range(n_keys):
        onsets, flags = rate_matched_onsets(
            int(truth.onsets[realization].size), geometry.first_decision, geometry.last_covered
        )
        mapping = state.earliest_flag[realization]
        for onset, flag in zip(onsets.tolist(), flags.tolist(), strict=True):
            mapping.setdefault(onset, flag)


def _summarise(
    *,
    model: str,
    regime: str,
    observation_mode: str,
    thresholds: QuiescenceThresholds,
    rule: str,
    keys: Sequence[RealizationKey],
    truth: _TruthState,
    state: _DetectorState,
    fs_hz: float,
    tolerance_s: float,
    n_boot: int = QUIESCENCE_N_BOOT,
    ci_level: float = QUIESCENCE_CI_LEVEL,
    bootstrap_seed: int = QUIESCENCE_BOOTSTRAP_SEED,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Match onsets per realization and group the result by grid cell, then by sea state."""
    leads: list[dict[str, object]] = []
    per_realization: dict[tuple[str, float, float], list[int]] = {}
    matched_counts = np.zeros(len(keys), dtype=np.int64)
    predicted_counts = np.zeros(len(keys), dtype=np.int64)
    true_counts = np.zeros(len(keys), dtype=np.int64)
    lead_by_index: list[FloatArray] = []
    for index, key in enumerate(keys):
        per_realization.setdefault((str(key[0]), float(key[1]), float(key[2])), []).append(index)
        true_onsets = truth.onsets[index]
        predicted_map = state.earliest_flag[index]
        predicted = np.asarray(sorted(predicted_map), dtype=np.int64)
        matched_pred, matched_true, _ = match_onsets(predicted, true_onsets, fs_hz, tolerance_s)
        true_counts[index] = int(true_onsets.size)
        predicted_counts[index] = int(predicted.size)
        matched_counts[index] = int(matched_pred.size)
        if matched_pred.size == 0:
            lead_by_index.append(np.zeros(0, dtype=np.float64))
            continue
        flag_samples = np.asarray(
            [predicted_map[int(predicted[i])] for i in matched_pred.tolist()], dtype=np.int64
        )
        matched_onsets = true_onsets[matched_true]
        values = lead_times(flag_samples, matched_onsets, fs_hz)
        lead_by_index.append(values)
        for onset, flag, lead in zip(
            matched_onsets.tolist(), flag_samples.tolist(), values.tolist(), strict=True
        ):
            leads.append(
                {
                    "model": model,
                    "regime": regime,
                    "threshold_set": thresholds.name,
                    "rule": rule,
                    "ss": str(key[0]),
                    "heading_deg": float(key[1]),
                    "speed_kn": float(key[2]),
                    "vessel": str(key[3]),
                    "seed": int(key[4]),
                    "true_onset_sample": int(onset),
                    "flag_sample": int(flag),
                    "lead_s": float(lead),
                }
            )

    def _counts(members: Sequence[int]) -> _GroupCounts:
        picked = np.asarray(members, dtype=np.int64)
        gathered = [lead_by_index[index] for index in members]
        return _GroupCounts(
            n_true=true_counts[picked],
            n_pred=predicted_counts[picked],
            n_matched=matched_counts[picked],
            n_excluded_true=np.asarray(truth.n_excluded, dtype=np.int64)[picked],
            n_excluded_pred=np.asarray(state.n_excluded, dtype=np.int64)[picked],
            quiescent=np.asarray(truth.n_quiescent, dtype=np.int64)[picked],
            evaluated=np.asarray(truth.n_evaluated, dtype=np.int64)[picked],
            leads=(np.concatenate(gathered) if gathered else np.zeros(0, dtype=np.float64)),
        )

    common = {
        "model": model,
        "regime": regime,
        "observation_mode": observation_mode,
        "thresholds": thresholds,
        "rule": rule,
        "fs_hz": fs_hz,
        "n_boot": n_boot,
        "ci_level": ci_level,
        "bootstrap_seed": bootstrap_seed,
    }
    summary: list[dict[str, object]] = [
        _row(
            group_level=CELL_LEVEL,
            sea_state=cell[0],
            heading_deg=cell[1],
            speed_kn=cell[2],
            counts=_counts(per_realization[cell]),
            **common,  # type: ignore[arg-type]
        )
        for cell in sorted(per_realization)
    ]
    by_sea_state: dict[str, list[int]] = {}
    for cell, members in per_realization.items():
        by_sea_state.setdefault(cell[0], []).extend(members)
    summary.extend(
        _row(
            group_level=SEA_STATE_LEVEL,
            sea_state=sea_state,
            heading_deg=float("nan"),
            speed_kn=float("nan"),
            counts=_counts(sorted(by_sea_state[sea_state])),
            **common,  # type: ignore[arg-type]
        )
        for sea_state in sorted(by_sea_state)
    )
    return summary, leads


def _quantile(values: FloatArray, level: float) -> float:
    """Return a quantile of the lead-time sample, or NaN when there is none."""
    if values.size == 0:
        return float("nan")
    return float(np.quantile(values, level))


def _interval_bounds(raw: Tensor, head: HeadKind, levels: tuple[float, ...]) -> Tensor:
    """Return a model's two-sided 90 % interval bounds, in the model's own space."""
    return PredictiveDistribution(raw, head, levels).quantiles_at(INTERVAL_LEVELS)


def evaluate_quiescence(
    models: Mapping[str, ForecastModel],
    dataset: DeckMotionDataset,
    *,
    fs_hz: float,
    threshold_sets: Sequence[QuiescenceThresholds] = (PERMISSIVE, STRICT),
    tolerance_s: float = 0.5,
    include_always_quiescent: bool = True,
    batch_size: int = 4096,
    num_workers: int = 0,
    device: str = "cpu",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the quiescent-window detector for every model on identical windows."""
    if not models:
        raise ValueError("models is empty; there is nothing to evaluate")
    if not fs_hz > 0.0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")
    spec = dataset.window_spec
    dof_names = tuple(dataset.target_columns)
    channels = decision_channel_index(dof_names)
    n_targets = len(dof_names)
    keys = list(dataset.realization_keys)
    n_keys = len(keys)
    per_realization = dataset.windows_per_realization
    if n_keys * per_realization != len(dataset):
        raise RuntimeError(
            f"dataset reports {len(dataset)} windows but {n_keys} realizations x "
            f"{per_realization} windows each is {n_keys * per_realization}"
        )

    geometry = _geometry(dataset)
    trajectories = _true_trajectories(dataset)
    truth = {
        thresholds.name: _truth_state(trajectories, thresholds, fs_hz, geometry)
        for thresholds in threshold_sets
    }

    def _new_state() -> _DetectorState:
        return _DetectorState([{} for _ in range(n_keys)], [0] * n_keys)

    heads = {name: _head_of(model) for name, model in models.items()}
    states: dict[tuple[str, str, str], _DetectorState] = {}
    for name in models:
        rules = ("point",) if heads[name][0] == "point" else RULES
        for rule in rules:
            for thresholds in threshold_sets:
                states[(name, rule, thresholds.name)] = _new_state()

    stats = dataset.norm_stats.subset(dof_names)
    torch_device = torch.device(device)
    previous_modes: dict[str, bool] = {}
    for name, model in models.items():
        if isinstance(model, nn.Module):
            previous_modes[name] = model.training
            model.to(torch_device)
            model.eval()

    loader = make_dataloader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, seed=0
    )
    offset = 0
    try:
        with torch.no_grad():
            for x, _, window_mean in loader:
                batch = int(x.shape[0])
                indices = np.arange(offset, offset + batch, dtype=np.int64)
                realization_index = indices // per_realization
                decision_times = geometry.decision_times[indices % per_realization]
                mean = window_mean.double()
                inputs = x.to(torch_device)
                for name, model in models.items():
                    head, levels, width = heads[name]
                    raw = model.forward(inputs).detach().to("cpu", torch.float64)
                    expected = (batch, spec.max_horizon, n_targets, width)
                    if head == "point":
                        if tuple(raw.shape) != expected[:3]:
                            raise ValueError(
                                f"model {name!r} returned shape {tuple(raw.shape)}, "
                                f"expected {expected[:3]}"
                            )
                        point_raw = raw
                    else:
                        if tuple(raw.shape) != expected:
                            raise ValueError(
                                f"model {name!r} returned shape {tuple(raw.shape)}, "
                                f"expected {expected}"
                            )
                        point_raw = PredictiveDistribution(raw, head, levels).point()
                    point = invert_norm(point_raw, stats, mean).numpy()
                    for thresholds in threshold_sets:
                        _fold(
                            states[(name, "point", thresholds.name)],
                            point,
                            channels,
                            thresholds,
                            decision_times,
                            realization_index,
                            fs_hz,
                            geometry,
                        )
                    if head == "point":
                        continue
                    bounds = invert_norm(_interval_bounds(raw, head, levels), stats, mean).numpy()
                    conservative = np.maximum(np.abs(bounds[..., 0]), np.abs(bounds[..., 1]))
                    for thresholds in threshold_sets:
                        _fold(
                            states[(name, "interval", thresholds.name)],
                            conservative,
                            channels,
                            thresholds,
                            decision_times,
                            realization_index,
                            fs_hz,
                            geometry,
                        )
                offset += batch
    finally:
        for name, was_training in previous_modes.items():
            module = models[name]
            if isinstance(module, nn.Module) and was_training:
                module.train()

    if include_always_quiescent:
        for thresholds in threshold_sets:
            state = _new_state()
            states[(ALWAYS_QUIESCENT, "point", thresholds.name)] = state
            _fold_always_quiescent(state, geometry, n_keys)
            chance = _new_state()
            states[(RATE_MATCHED, "point", thresholds.name)] = chance
            _fold_rate_matched(chance, geometry, truth[thresholds.name], n_keys)

    observation_mode = _observation_mode(dof_names)
    summary_rows: list[dict[str, object]] = []
    lead_rows: list[dict[str, object]] = []
    for (name, rule, threshold_name), state in states.items():
        thresholds = next(t for t in threshold_sets if t.name == threshold_name)
        rows, leads = _summarise(
            model=name,
            regime=dataset.regime,
            observation_mode=observation_mode,
            thresholds=thresholds,
            rule=rule,
            keys=keys,
            truth=truth[threshold_name],
            state=state,
            fs_hz=fs_hz,
            tolerance_s=tolerance_s,
        )
        summary_rows.extend(rows)
        lead_rows.extend(leads)

    summary = pd.DataFrame(summary_rows, columns=list(QUIESCENCE_COLUMNS)).sort_values(
        ["model", "threshold_set", "rule", "group_level", "ss", "heading_deg", "speed_kn"],
        ignore_index=True,
    )
    lead_frame = pd.DataFrame(lead_rows, columns=list(LEAD_TIME_COLUMNS))
    return summary, lead_frame


def summarize_quiescence(cells: pd.DataFrame) -> pd.DataFrame:
    """Average the scorable grid cells of each regime, then the training seeds.

    `f1_std` is the spread over training seeds; it is NaN for deterministic detectors.
    """
    keys = ["model", "regime", "threshold_set", "rule"]
    grid = cells[cells["group_level"] == CELL_LEVEL]
    n_total = grid.groupby([*keys, "train_seed"]).size().groupby(keys).first()
    scorable = grid[grid["scorable"].astype(bool)]
    per_seed = scorable.groupby([*keys, "train_seed"], as_index=False).agg(
        n_cells=("f1", "size"),
        base_rate=("base_rate", "mean"),
        f1=("f1", "mean"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
        false_alarms_per_min=("false_alarms_per_min", "mean"),
        lead_p50_s=("lead_p50", "mean"),
    )
    out = per_seed.groupby(keys, as_index=False).agg(
        n_seeds=("train_seed", "nunique"),
        n_cells=("n_cells", "first"),
        base_rate=("base_rate", "first"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        precision_mean=("precision", "mean"),
        recall_mean=("recall", "mean"),
        false_alarms_per_min_mean=("false_alarms_per_min", "mean"),
        lead_p50_s_mean=("lead_p50_s", "mean"),
    )
    totals = n_total.rename("n_cells_total").reset_index()
    out = out.merge(totals, on=keys, validate="one_to_one")
    out.insert(list(out.columns).index("n_cells") + 1, "n_cells_total", out.pop("n_cells_total"))
    return out
