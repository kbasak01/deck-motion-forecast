"""Forecast-versus-truth figure with prediction intervals."""

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from dmf.typedefs import FloatArray

__all__ = [
    "IntervalPanel",
    "plot_interval_fan_grid",
]

TRUTH_COLOUR: str = "0.1"

PERSISTENCE_COLOUR: str = "0.55"


def _require_same_length(**series: FloatArray) -> int:
    """Check that every named series is one-dimensional and of one common length."""
    lengths = {}
    for name, values in series.items():
        array = np.asarray(values)
        if array.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
        lengths[name] = int(array.size)
    if len(set(lengths.values())) > 1:
        raise ValueError(f"series differ in length: {lengths}")
    return next(iter(lengths.values()))


def _draw_interval_fan(
    axes: Axes,
    t_s: FloatArray,
    truth: FloatArray,
    median: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    persistence: FloatArray | None,
    coverage: float,
    *,
    legend: bool,
) -> float:
    """Draw one interval fan onto existing axes and return its measured coverage."""
    time = np.asarray(t_s, dtype=np.float64)
    truth_a = np.asarray(truth, dtype=np.float64)
    lower_a = np.asarray(lower, dtype=np.float64)
    upper_a = np.asarray(upper, dtype=np.float64)
    measured = float(np.mean((truth_a >= lower_a) & (truth_a <= upper_a)))

    axes.fill_between(
        time, lower_a, upper_a, color="tab:blue", alpha=0.22, label=f"{coverage:.0%} interval"
    )
    if persistence is not None:
        axes.plot(
            time,
            np.asarray(persistence, dtype=np.float64),
            color=PERSISTENCE_COLOUR,
            linewidth=1.0,
            linestyle="--",
            label="persistence",
        )
    axes.plot(
        time,
        np.asarray(median, dtype=np.float64),
        color="tab:blue",
        linewidth=1.4,
        label="predictive median",
    )
    axes.plot(time, truth_a, color=TRUTH_COLOUR, linewidth=1.2, label="truth")
    missed = (truth_a < lower_a) | (truth_a > upper_a)
    if bool(missed.any()):
        axes.plot(
            time[missed],
            truth_a[missed],
            linestyle="none",
            marker="o",
            markersize=3.0,
            color="tab:red",
            label="outside the band",
        )
    axes.grid(True, alpha=0.3)
    if legend:
        axes.legend(loc="upper right", fontsize=8, ncol=2)
    return measured


@dataclass(frozen=True)
class IntervalPanel:
    """One panel of a multi-panel interval figure."""

    title: str
    t_s: FloatArray
    truth: FloatArray
    median: FloatArray
    lower: FloatArray
    upper: FloatArray
    persistence: FloatArray


def plot_interval_fan_grid(
    panels: Sequence[IntervalPanel],
    dof_name: str,
    units: str,
    coverage: float,
    horizon_s: float,
    cell_label: str,
) -> Figure:
    """Plot several interval fans of the same cell as stacked panels."""
    if not panels:
        raise ValueError("panels must be non-empty")
    figure, axes_list = plt.subplots(
        len(panels), 1, figsize=(9.5, 3.0 * len(panels) + 0.8), sharex=True, sharey=True
    )
    axes_seq = np.atleast_1d(axes_list).tolist()
    for index, (panel, axes) in enumerate(zip(panels, axes_seq, strict=True)):
        _require_same_length(
            t_s=panel.t_s,
            truth=panel.truth,
            median=panel.median,
            lower=panel.lower,
            upper=panel.upper,
            persistence=panel.persistence,
        )
        measured = _draw_interval_fan(
            axes,
            panel.t_s,
            panel.truth,
            panel.median,
            panel.lower,
            panel.upper,
            panel.persistence,
            coverage,
            legend=index == 0,
        )
        axes.set_title(
            f"{panel.title}: nominal {coverage:.0%}, measured {measured:.0%} on this span",
            fontsize=10,
        )
        axes.set_ylabel(f"{dof_name} ({units})")
    axes_seq[-1].set_xlabel("time (s)")
    figure.suptitle(
        f"{dof_name} forecast at {horizon_s:g} s lead, {cell_label} (simulated)",
        fontsize=11,
    )
    figure.tight_layout()
    return figure
