"""Draw the forecast-interval figure and the accuracy-latency figure into results/figures/.

The interval figure is drawn from results/figures/forecast_trace.npz. `--extract` rebuilds that
file from the corpus and the checkpoints first.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from dmf.config import load_experiment  # noqa: E402
from dmf.viz.forecast_plots import IntervalPanel, plot_interval_fan_grid  # noqa: E402
from dmf.viz.pareto import plot_latency_accuracy_pareto  # noqa: E402
from dmf.viz.traces import (  # noqa: E402
    TRACE_ALPHA,
    TRACE_MODELS,
    extract_trace,
    load_traces,
    save_traces,
)


def draw_intervals(trace_path: Path, out: Path) -> None:
    traces = load_traces(trace_path)
    ss, heading_deg, speed_kn, vessel = traces[0].cell.split("|")
    panels = [
        IntervalPanel(
            title=trace.model,
            t_s=trace.t_s,
            truth=trace.truth,
            median=trace.median,
            lower=trace.lower,
            upper=trace.upper,
            persistence=trace.persistence,
        )
        for trace in traces
    ]
    figure = plot_interval_fan_grid(
        panels,
        traces[0].dof,
        "deg",
        1.0 - TRACE_ALPHA,
        traces[0].horizon_s,
        f"{ss}, beam seas ({float(heading_deg):g} deg), {float(speed_kn):g} kn, {vessel}",
    )
    figure.savefig(out, dpi=140)


def draw_pareto(results: Path, out: Path) -> None:
    """Skill at pitch, 10 s, in distribution, against the batch-1 median latency."""
    latency = pd.read_csv(results / "latency" / "latency.csv")
    latency = latency[latency["batch_size"] == 1].copy()
    latency["label"] = latency["model"] + "\n" + latency["backend"] + " " + latency["device"]
    latency["backend"] = latency["backend"] + " (" + latency["device"] + ")"
    skill = pd.concat(
        pd.read_csv(results / name / "baselines.csv") for name in ("accuracy", "intervals")
    ).drop_duplicates(["model", "regime", "dof", "horizon_s"])
    skill = skill[
        (skill["regime"] == "id") & (skill["dof"] == "pitch") & (skill["horizon_s"] == 10)
    ]
    frame = latency.merge(skill[["model", "skill_mean"]], on="model", validate="many_to_one")
    plot_latency_accuracy_pareto(frame).savefig(out, dpi=140)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, help="default: <results-dir>/figures")
    parser.add_argument("--extract", action="store_true", help="rebuild the trace file first")
    parser.add_argument("--corpus", type=Path, default=Path("artifacts/corpus"))
    parser.add_argument("--checkpoints", type=Path, default=Path("artifacts/checkpoints"))
    args = parser.parse_args(argv)
    out_dir = args.out_dir or args.results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    trace_path = args.results_dir / "figures" / "forecast_trace.npz"
    if args.extract:
        trace_path = out_dir / "forecast_trace.npz"
        traces = extract_trace(
            load_experiment(Path("configs/experiment/probabilistic.yaml")),
            corpus_root=args.corpus,
            checkpoint_root=args.checkpoints,
            regime="id",
            model_labels=TRACE_MODELS,
        )
        save_traces(trace_path, traces)
    draw_intervals(trace_path, out_dir / "forecast_intervals.png")
    draw_pareto(args.results_dir, out_dir / "latency_pareto.png")
    print(f"wrote {out_dir / 'forecast_intervals.png'} and {out_dir / 'latency_pareto.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
