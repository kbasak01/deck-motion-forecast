"""Quiescent-window detection: landing limits, onset matching and scores."""

import math
from dataclasses import dataclass

import numpy as np

from dmf.typedefs import BoolArray, FloatArray, IntArray

__all__ = [
    "PERMISSIVE",
    "STRICT",
    "QuiescenceThresholds",
    "base_rate",
    "detect_quiescent_mask",
    "false_alarms_per_minute",
    "lead_times",
    "match_onsets",
    "precision_recall_f1",
    "scorable_onsets",
    "sustain_samples",
    "window_onsets",
]

# Floating-point slack used when converting a duration in seconds to a sample count and when
# comparing a timing difference against a tolerance.
_EPS: float = 1e-9


@dataclass(frozen=True)
class QuiescenceThresholds:
    """Two-sided limits that must hold for at least `sustain_s` to make a landing window."""

    roll_deg: float
    pitch_deg: float
    heave_rate_mps: float
    sustain_s: float
    name: str


PERMISSIVE: QuiescenceThresholds = QuiescenceThresholds(3.0, 2.0, 0.8, 2.0, "permissive")

STRICT: QuiescenceThresholds = QuiescenceThresholds(1.5, 1.0, 0.4, 3.0, "strict")


def sustain_samples(sustain_s: float, fs_hz: float) -> int:
    """Convert a sustain requirement in seconds to a minimum run length in samples."""
    return max(1, int(math.ceil(sustain_s * fs_hz - _EPS)))


def _run_bounds(mask: BoolArray) -> tuple[IntArray, IntArray]:
    """Return the half-open bounds of every True run in a boolean mask."""
    flags = np.asarray(mask, dtype=bool).astype(np.int8)
    padded = np.concatenate(([np.int8(0)], flags, [np.int8(0)]))
    edges = np.diff(padded.astype(np.int16))
    starts = np.flatnonzero(edges == 1).astype(np.int64)
    stops = np.flatnonzero(edges == -1).astype(np.int64)
    return starts, stops


def detect_quiescent_mask(
    roll_deg: FloatArray,
    pitch_deg: FloatArray,
    heave_rate_mps: FloatArray,
    thresholds: QuiescenceThresholds,
    fs_hz: float,
) -> BoolArray:
    """Mark the samples that lie inside a sustained quiescent window."""
    roll = np.asarray(roll_deg, dtype=np.float64)
    pitch = np.asarray(pitch_deg, dtype=np.float64)
    heave_rate = np.asarray(heave_rate_mps, dtype=np.float64)
    lengths = {roll.shape, pitch.shape, heave_rate.shape}
    if len(lengths) != 1:
        raise ValueError(
            f"roll, pitch and heave_rate must have the same shape, got "
            f"{roll.shape}, {pitch.shape}, {heave_rate.shape}"
        )

    with np.errstate(invalid="ignore"):
        instantaneous = (
            (np.abs(roll) <= thresholds.roll_deg)
            & (np.abs(pitch) <= thresholds.pitch_deg)
            & (np.abs(heave_rate) <= thresholds.heave_rate_mps)
        )

    minimum = sustain_samples(thresholds.sustain_s, fs_hz)
    sustained: BoolArray = np.zeros(instantaneous.shape, dtype=np.bool_)
    starts, stops = _run_bounds(instantaneous)
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        if stop - start >= minimum:
            sustained[start:stop] = True
    return sustained


def window_onsets(mask: BoolArray) -> IntArray:
    """Find the first sample index of each quiescent window."""
    starts, _ = _run_bounds(mask)
    return starts


def scorable_onsets(mask: BoolArray, first_decision_idx: int = 0) -> tuple[IntArray, int]:
    """Return the onsets a detector could actually have been scored on, and the rest."""
    if first_decision_idx < 0:
        raise ValueError(f"first_decision_idx must be non-negative, got {first_decision_idx}")
    flags = np.asarray(mask, dtype=bool).reshape(-1)
    starts, stops = _run_bounds(flags)
    keep = (starts > first_decision_idx) & (stops < flags.size)
    return starts[keep], int(np.count_nonzero(~keep))


def match_onsets(
    predicted_onsets: IntArray,
    true_onsets: IntArray,
    fs_hz: float,
    tolerance_s: float = 0.5,
) -> tuple[IntArray, IntArray, IntArray]:
    """Match predicted window onsets to true onsets within a timing tolerance."""
    if tolerance_s < 0.0:
        raise ValueError(f"tolerance_s must be non-negative, got {tolerance_s}")
    predicted = np.asarray(predicted_onsets, dtype=np.int64).reshape(-1)
    true = np.asarray(true_onsets, dtype=np.int64).reshape(-1)

    if predicted.size == 0 or true.size == 0:
        empty: IntArray = np.zeros(0, dtype=np.int64)
        return empty, empty.copy(), np.arange(true.size, dtype=np.int64)

    delta_s = np.abs(predicted[:, None] - true[None, :]).astype(np.float64) / fs_hz
    within = np.flatnonzero((delta_s <= tolerance_s + _EPS).reshape(-1))
    pred_idx, true_idx = np.unravel_index(within, delta_s.shape)
    order = np.lexsort((pred_idx, true_idx, delta_s.reshape(-1)[within]))

    pred_taken = np.zeros(predicted.size, dtype=bool)
    true_taken = np.zeros(true.size, dtype=bool)
    pairs: list[tuple[int, int]] = []
    for position in order.tolist():
        p = int(pred_idx[position])
        t = int(true_idx[position])
        if pred_taken[p] or true_taken[t]:
            continue
        pred_taken[p] = True
        true_taken[t] = True
        pairs.append((t, p))

    pairs.sort()
    matched_true = np.asarray([t for t, _ in pairs], dtype=np.int64)
    matched_pred = np.asarray([p for _, p in pairs], dtype=np.int64)
    unmatched_true = np.flatnonzero(~true_taken).astype(np.int64)
    return matched_pred, matched_true, unmatched_true


def precision_recall_f1(
    n_matched: int, n_predicted: int, n_true: int
) -> tuple[float, float, float]:
    """Compute precision, recall and F1 on window onsets."""
    for name, value in (
        ("n_matched", n_matched),
        ("n_predicted", n_predicted),
        ("n_true", n_true),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
    if n_matched > n_predicted:
        raise ValueError(f"n_matched ({n_matched}) exceeds n_predicted ({n_predicted})")
    if n_matched > n_true:
        raise ValueError(f"n_matched ({n_matched}) exceeds n_true ({n_true})")
    precision = n_matched / n_predicted if n_predicted > 0 else 0.0
    recall = n_matched / n_true if n_true > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0.0 else 0.0
    return float(precision), float(recall), float(f1)


def lead_times(
    predicted_flag_idx: IntArray,
    true_onsets: IntArray,
    fs_hz: float,
) -> FloatArray:
    """Measure how far ahead of each true onset the model first flagged the window."""
    flags = np.asarray(predicted_flag_idx, dtype=np.int64).reshape(-1)
    onsets = np.asarray(true_onsets, dtype=np.int64).reshape(-1)
    if flags.shape != onsets.shape:
        raise ValueError(
            f"predicted_flag_idx and true_onsets must have the same length, got "
            f"{flags.size} and {onsets.size}"
        )
    return (onsets - flags).astype(np.float64) / fs_hz


def false_alarms_per_minute(n_false_positives: int, duration_s: float) -> float:
    """Compute the false-alarm rate."""
    if not duration_s > 0.0:
        raise ValueError(f"duration_s must be strictly positive, got {duration_s}")
    return 60.0 * float(n_false_positives) / float(duration_s)


def base_rate(mask: BoolArray) -> float:
    """Compute the fraction of time the deck is genuinely quiescent."""
    flags = np.asarray(mask, dtype=bool).reshape(-1)
    if flags.size == 0:
        return 0.0
    return float(np.count_nonzero(flags)) / float(flags.size)
