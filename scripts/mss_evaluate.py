"""Score the `unseen_vessel` models on MSS motion of the same hull, without refitting.

The corpus side of the comparison is read from the per-cell table that scripts/evaluate.py writes.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from dmf.config import ExperimentConfig, load_experiment
from dmf.data.dataset import DeckMotionDataset
from dmf.data.normalize import NormStats
from dmf.data.splits import build_split, load_manifest
from dmf.data.windows import WindowSpec, window_spec_from_config
from dmf.eval.external import assert_corpus_units, evaluate_trajectories
from dmf.eval.tables import write_table
from dmf.models.base import BaseForecaster
from dmf.train.closed_form import TrainingMoments
from dmf.train.experiment import load_or_fit

REGIME = "unseen_vessel"
MODELS = (
    "persistence",
    "window_mean",
    "damped_persistence",
    "ar10",
    "ar20",
    "ar40",
    "dlinear_ols",
    "dlinear",
    "tcn",
    "lstm",
    "transformer",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mss/s175_ss5.yaml"))
    parser.add_argument("--experiment", type=Path, default=Path("configs/experiment/deep.yaml"))
    parser.add_argument("--mss-dir", type=Path, default=Path("artifacts/mss"))
    parser.add_argument("--corpus", type=Path, default=Path("artifacts/corpus"))
    parser.add_argument("--checkpoints", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument(
        "--corpus-cells", type=Path, default=Path("results/accuracy/baselines_by_cell.csv")
    )
    parser.add_argument("--grid-kind", default="mss", choices=("mss", "corpus"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/transfer"))
    parser.add_argument("--device", default="cpu")
    return parser


def load_models(
    cfg: ExperimentConfig, spec: WindowSpec, corpus: Path, checkpoints: Path, device: str
) -> tuple[dict[str, BaseForecaster], NormStats]:
    """Load the fitted models, keyed `label|seed`, and their training-split scale."""
    split = build_split(load_manifest(corpus), REGIME)
    train = DeckMotionDataset(corpus, split, "train", cfg.data, spec)
    val = DeckMotionDataset(corpus, split, "val", cfg.data, spec, stats=train.norm_stats)
    moments: dict[str, TrainingMoments] = {}
    models = {}
    for model_cfg in cfg.models:
        if model_cfg.label not in MODELS:
            continue
        for record in load_or_fit(
            model_cfg,
            spec=spec,
            train=train,
            val=val,
            experiment=cfg,
            moments_holder=moments,
            device=device,
            checkpoint_dir=checkpoints / cfg.name / REGIME,
        ):
            models[f"{record.label}|{record.seed}"] = record.model
    return models, train.norm_stats


def summarize(rows: pd.DataFrame, generator: str) -> pd.DataFrame:
    """Average skill and NRMSE over the (heading, speed) cells, then over training seeds.

    `skill_pooled` forms one skill per seed from the squared errors of all cells instead.
    MSS roll is zero in head seas by symmetry, so those cells have no signal and are left out.
    """
    rows = rows[~(rows["dof"].isin(["roll", "roll_rate"]) & (rows["heading_deg"] == 180.0))]
    keys = ["model", "dof", "horizon_samples", "horizon_s"]
    per_cell = rows.groupby([*keys, "seed", "heading_deg", "speed_kn"], as_index=False)[
        ["skill", "nrmse"]
    ].mean()
    per_seed = per_cell.groupby([*keys, "seed"], as_index=False)[["skill", "nrmse"]].mean()
    errors = rows.assign(
        sse=rows["rmse"] ** 2 * rows["n_windows"],
        sse_ref=rows["rmse_persistence"] ** 2 * rows["n_windows"],
    )
    sums = errors.groupby([*keys, "seed"], as_index=False)[["sse", "sse_ref"]].sum()
    sums["skill_pooled"] = 1.0 - sums["sse"] / sums["sse_ref"]
    per_seed = per_seed.merge(sums[[*keys, "seed", "skill_pooled"]], on=[*keys, "seed"])
    out = per_seed.groupby(keys, as_index=False).agg(
        n_seeds=("seed", "nunique"),
        skill_mean=("skill", "mean"),
        skill_std=("skill", "std"),
        skill_pooled_mean=("skill_pooled", "mean"),
        skill_pooled_std=("skill_pooled", "std"),
        nrmse_mean=("nrmse", "mean"),
        nrmse_std=("nrmse", "std"),
    )
    out.insert(0, "generator", generator)
    return out


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_cfg = yaml.safe_load(args.config.read_text())
    cfg = load_experiment(args.experiment)
    spec = window_spec_from_config(cfg.data)
    models, stats = load_models(cfg, spec, args.corpus, args.checkpoints, args.device)

    tables = []
    for heading in run_cfg["headings_deg"]:
        for speed in run_cfg["speeds_kn"]:
            pattern = f"S175_h{float(heading):05.1f}_u{float(speed):04.1f}_s*.csv"
            frames = []
            for path in sorted((args.mss_dir / args.grid_kind).glob(pattern)):
                frame = pd.read_csv(path)
                frame.attrs["record"] = path.stem
                frames.append(frame)
            assert_corpus_units(frames, cfg.data.input_channels)
            table = evaluate_trajectories(
                models,
                frames,
                stats=stats,
                spec=spec,
                input_channels=cfg.data.input_channels,
                target_dofs=cfg.data.target_dofs,
                horizons=cfg.data.horizons,
                fs_hz=float(run_cfg["record"]["fs_hz"]),
                device=args.device,
                persistence_key="persistence|0",
            )
            table["heading_deg"] = float(heading)
            table["speed_kn"] = float(speed)
            tables.append(table)
            print(f"[mss] heading {heading} deg, {speed} kn: {len(frames)} records")
    mss = pd.concat(tables, ignore_index=True)
    mss[["model", "seed"]] = mss["model"].str.split("|", expand=True)

    cells = pd.read_csv(args.corpus_cells)
    corpus = cells[
        (cells["regime"] == REGIME)
        & (cells["ss"] == "SS5")
        & cells["heading_deg"].isin([float(h) for h in run_cfg["headings_deg"]])
        & cells["model"].isin(MODELS)
    ]
    transfer = pd.concat([summarize(corpus, "corpus"), summarize(mss, "mss")], ignore_index=True)
    print(f"wrote {write_table(transfer, args.results_dir / 'transfer.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
