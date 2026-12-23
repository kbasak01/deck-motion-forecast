"""Build the tables in results/tables/ from the CSVs in results/."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from dmf.data.splits import REGIMES
from dmf.eval.tables import to_markdown

COVERAGE_BAND = (0.85, 0.95)  # accepted PICP of a nominal 90% interval
NULLS = ("always_quiescent", "rate_matched")
DEEP = ("tcn", "transformer", "lstm")


def fmt(mean: float, std: float = float("nan"), digits: int = 4) -> str:
    """Format a mean, with its spread over seeds where there is one."""
    text = f"{mean:.{digits}f}"
    return text if pd.isna(std) else f"{text} ± {std:.{digits}f}"


def accuracy(results: Path, dof: str, horizon_s: float) -> pd.DataFrame:
    """Skill against persistence per regime at one channel and lead time."""
    table = pd.read_csv(results / "accuracy" / "baselines.csv")
    table = table[(table["dof"] == dof) & (table["horizon_s"] == horizon_s)]
    order = table[table["regime"] == "id"].sort_values("skill_mean")
    rows = []
    for _, base in order.iterrows():
        row = {"model": base["model"], "params": int(base["n_params"])}
        for regime in REGIMES:
            cell = table[(table["model"] == base["model"]) & (table["regime"] == regime)].iloc[0]
            row[regime] = fmt(cell["skill_mean"], cell["skill_std"])
        row["nrmse (id)"] = f"{base['nrmse_mean']:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)


def contrasts(results: Path) -> pd.DataFrame:
    """Cells where a deep model beats / loses to dlinear_ols (paired 95% interval excludes 0)."""
    table = pd.read_csv(results / "accuracy" / "paired_contrasts.csv")
    table = table[(table["model_b"] == "dlinear_ols") & table["model_a"].isin(DEEP)]
    table = table[table["regime"] != "unseen_heading"]
    cells = table.groupby(["model_a", "regime", "dof", "horizon_s"], as_index=False).agg(
        lo=("ci_lo", "min"), hi=("ci_hi", "max")
    )
    rows = []
    for name, band in (("1-5 s", cells["horizon_s"] <= 5), ("10-15 s", cells["horizon_s"] > 5)):
        row: dict[str, object] = {"lead time": name, "cells": int(band.sum() / len(DEEP))}
        for model in DEEP:
            part = cells[band & (cells["model_a"] == model)]
            row[model] = f"{int((part['lo'] > 0).sum())} / {int((part['hi'] < 0).sum())}"
        rows.append(row)
    return pd.DataFrame(rows)


def intervals(results: Path) -> pd.DataFrame:
    """Coverage and Winkler score of every interval model, by regime."""
    table = pd.concat(
        [
            pd.read_csv(results / "residual_interval" / "probabilistic.csv"),
            pd.read_csv(results / "intervals" / "probabilistic.csv"),
        ]
    )
    rows = []
    for model, group in table.groupby("model"):
        row: dict[str, object] = {"model": model}
        for regime in REGIMES:
            part = group[group["regime"] == regime]
            row[regime] = f"{int(part['picp_mean'].between(*COVERAGE_BAND).sum())} / {len(part)}"
        inside = group[group["regime"] == "id"]
        row["median Winkler (id)"] = f"{inside['winkler_mean'].median():.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def conformal(results: Path) -> pd.DataFrame:
    """Effect of split-conformal calibration on the six interval heads."""
    keys = ["model", "regime", "dof", "horizon_samples"]
    after = pd.read_csv(results / "conformal" / "conformal.csv")
    after["model"] = after["model"].str.removesuffix("_conformal")
    both = pd.read_csv(results / "intervals" / "probabilistic.csv").merge(
        after, on=keys, suffixes=("", "_cal"), validate="one_to_one"
    )
    rows = []
    for regime in REGIMES:
        cell = both[both["regime"] == regime]
        picp, cal = cell["picp_mean"], cell["picp_mean_cal"]
        width = cell["mean_interval_width_mean_cal"] / cell["mean_interval_width_mean"] - 1
        winkler = cell["winkler_mean_cal"] / cell["winkler_mean"] - 1
        rows.append(
            {
                "regime": regime,
                "cells in band": f"{int(picp.between(*COVERAGE_BAND).sum())} -> "
                f"{int(cal.between(*COVERAGE_BAND).sum())} of {len(cell)}",
                "median coverage": f"{picp.median():.4f} -> {cal.median():.4f}",
                "cells further from 0.90": f"{((cal - 0.9).abs() > (picp - 0.9).abs()).mean():.1%}",
                "mean width change": f"{width.mean():+.1%}",
                "median Winkler change": f"{winkler.median():+.1%}",
            }
        )
    return pd.DataFrame(rows)


def quiescence(results: Path) -> pd.DataFrame:
    """Best interval-rule and point-rule detector per regime and limit set."""
    table = pd.concat(
        [pd.read_csv(results / name / "quiescence.csv") for name in ("accuracy", "intervals")]
    ).drop_duplicates(["model", "regime", "threshold_set", "rule"])
    rows = []
    for regime in REGIMES:
        for limits in ("permissive", "strict"):
            cell = table[(table["regime"] == regime) & (table["threshold_set"] == limits)]
            row: dict[str, object] = {
                "regime": regime,
                "limits": limits,
                "cells with onsets": f"{cell['n_cells'].iloc[0]} / {cell['n_cells_total'].iloc[0]}",
                "base rate": f"{cell['base_rate'].iloc[0]:.4f}",
            }
            for rule in ("interval", "point"):
                pool = cell[(cell["rule"] == rule) & ~cell["model"].isin(NULLS)]
                best = pool.loc[pool["f1_mean"].idxmax()]
                row[f"best {rule} rule"] = f"{best['model']} {fmt(best['f1_mean'], best['f1_std'])}"
                row[f"false alarms/min ({rule})"] = f"{best['false_alarms_per_min_mean']:.1f}"
            for null in NULLS:
                row[null] = f"{cell.loc[cell['model'] == null, 'f1_mean'].iloc[0]:.4f}"
            rows.append(row)
    return pd.DataFrame(rows)


def transfer(results: Path, dof: str = "pitch", horizon_s: float = 10.0) -> pd.DataFrame:
    """Skill of the same checkpoints on corpus and MSS motion of the S175 hull."""
    table = pd.read_csv(results / "transfer" / "transfer.csv")
    table = table[(table["dof"] == dof) & (table["horizon_s"] == horizon_s)]
    wide = table.set_index(["generator", "model"])
    mss = wide.loc["mss"].sort_values("skill_mean", ascending=False)
    rows = []
    for model, cell in mss.iterrows():
        corpus = wide.loc[("corpus", model)]
        rows.append(
            {
                "model": model,
                "corpus": fmt(corpus["skill_mean"], corpus["skill_std"]),
                "MSS": fmt(cell["skill_mean"], cell["skill_std"]),
                "change": f"{cell['skill_mean'] - corpus['skill_mean']:+.3f}",
                "MSS, pooled errors": fmt(cell["skill_pooled_mean"], cell["skill_pooled_std"]),
                "MSS nrmse": f"{cell['nrmse_mean']:.3f}",
            }
        )
    return pd.DataFrame(rows)


def latency(results: Path) -> pd.DataFrame:
    """Batch-1 latency, p50 / p99 in ms, one CPU thread."""
    table = pd.read_csv(results / "latency" / "latency.csv")
    table = table[table["batch_size"] == 1].copy()
    table["config"] = table["backend"] + " (" + table["device"] + ")"
    table["cell"] = (
        table["p50_ms"].map("{:.3f}".format) + " / " + table["p99_ms"].map("{:.3f}".format)
    )
    return table.pivot(index="config", columns="model", values="cell").fillna("-").reset_index()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, help="default: <results-dir>/tables")
    args = parser.parse_args(argv)
    results = args.results_dir
    out_dir = args.out_dir or results / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "accuracy_pitch_10s": accuracy(results, "pitch", 10.0),
        "accuracy_heave_3s": accuracy(results, "heave", 3.0),
        "deep_vs_linear": contrasts(results),
        "intervals": intervals(results),
        "conformal": conformal(results),
        "quiescence": quiescence(results),
        "transfer_pitch_10s": transfer(results),
        "latency_batch1": latency(results),
    }
    for name, table in tables.items():
        (out_dir / f"{name}.md").write_text(to_markdown(table) + "\n", encoding="utf-8")
        print(f"wrote {out_dir / name}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
