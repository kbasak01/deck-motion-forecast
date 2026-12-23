"""Calibrate the trained interval heads on validation data and re-score them on test."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from dmf.config import ExperimentConfig, ModelConfig
from dmf.data.dataset import DeckMotionDataset
from dmf.data.splits import Split, assert_seed_disjoint, build_split, load_manifest
from dmf.data.windows import window_spec_from_config
from dmf.eval.conformal import CONFORMAL_MAX_WINDOWS, ConformalFit, calibrate_models
from dmf.eval.prob_runner import evaluate_probabilistic_models
from dmf.eval.runner import _check_norm_provenance
from dmf.eval.tables import build_probabilistic_table, write_table
from dmf.train.experiment import load_or_fit
from dmf.train.registry import MODEL_REGISTRY

__all__ = [
    "CONFORMAL_ARTIFACTS",
    "CONFORMAL_CALIBRATION_COLUMNS",
    "CONFORMAL_SUFFIX",
    "run_conformal",
    "run_regime_conformal",
]

# Files this driver writes, relative to its output root.
CONFORMAL_ARTIFACTS: dict[str, str] = {
    "conformal_by_seed": "conformal_by_seed.csv",
    "conformal": "conformal.csv",
    "calibration": "conformal_calibration.csv",
}

# Appended to the base label to key a calibrated row.
CONFORMAL_SUFFIX: str = "_conformal"

# The calibration state, one row per (regime, model, seed, dof, horizon).
CONFORMAL_CALIBRATION_COLUMNS: tuple[str, ...] = (
    "regime",
    "model",
    "seed",
    "dof",
    "horizon_samples",
    "gamma",
    "gamma_realization",
    "alpha",
    "n_windows_total",
    "n_windows_used",
    "n_realizations",
    "window_stride",
    "order_index",
    "n_degenerate_cells",
    "fitted_on",
    "norm_stats_fitted_on",
    "calibration_time_s",
)


def _interval_head_configs(cfg: ExperimentConfig) -> list[ModelConfig]:
    """Return the trained (SGD) interval heads of an experiment."""
    out: list[ModelConfig] = []
    for model_cfg in cfg.models:
        if model_cfg.head == "point":
            continue
        if MODEL_REGISTRY[model_cfg.name].FIT_KIND != "sgd":
            continue
        out.append(model_cfg)
    return out


def _calibration_rows(
    regime: str,
    label: str,
    seed: int,
    fit: ConformalFit,
    dofs: Sequence[str],
    horizons: Sequence[int],
) -> pd.DataFrame:
    """Flatten one fit report into per-cell calibration rows."""
    rows: list[dict[str, object]] = []
    for horizon in horizons:
        for channel, dof in enumerate(dofs):
            rows.append(
                {
                    "regime": regime,
                    "model": label,
                    "seed": seed,
                    "dof": dof,
                    "horizon_samples": horizon,
                    "gamma": float(fit.gamma[horizon - 1, channel]),
                    "gamma_realization": float(fit.gamma_realization[horizon - 1, channel]),
                    "alpha": fit.alpha,
                    "n_windows_total": fit.n_windows_total,
                    "n_windows_used": fit.n_windows_used,
                    "n_realizations": fit.n_realizations,
                    "window_stride": fit.window_stride,
                    "order_index": fit.order_index,
                    "n_degenerate_cells": fit.n_degenerate_cells,
                    "fitted_on": fit.fitted_on,
                    "norm_stats_fitted_on": fit.norm_stats_fitted_on,
                    "calibration_time_s": fit.calibration_time_s,
                }
            )
    return pd.DataFrame(rows, columns=list(CONFORMAL_CALIBRATION_COLUMNS))


def run_regime_conformal(
    cfg: ExperimentConfig,
    corpus_root: Path,
    regime: str,
    *,
    alpha: float = 0.1,
    checkpoint_root: Path = Path("artifacts/checkpoints"),
    device: str = "cpu",
    batch_size: int = 4096,
    num_workers: int = 4,
    max_windows: int = CONFORMAL_MAX_WINDOWS,
    signal_std_source: Path = Path("results/intervals/probabilistic.csv"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calibrate and re-score one regime."""
    spec = window_spec_from_config(cfg.data)
    split: Split = build_split(load_manifest(corpus_root), regime)  # type: ignore[arg-type]
    assert_seed_disjoint(split)
    train = DeckMotionDataset(corpus_root, split, "train", cfg.data, spec)
    val = DeckMotionDataset(corpus_root, split, "val", cfg.data, spec, stats=train.norm_stats)
    test = DeckMotionDataset(corpus_root, split, "test", cfg.data, spec, stats=train.norm_stats)
    _check_norm_provenance(test)

    heads = _interval_head_configs(cfg)
    if not heads:
        raise ValueError(f"{cfg.name} carries no SGD interval head to calibrate")

    records = []
    for model_cfg in heads:
        records.extend(
            load_or_fit(
                model_cfg,
                spec=spec,
                train=train,
                val=val,
                experiment=cfg,
                moments_holder={},
                device=device,
                checkpoint_dir=checkpoint_root / cfg.name / regime,
            )
        )
    base = {f"{r.label}@{r.seed}": r.model for r in records}
    fits = calibrate_models(
        base,
        val,
        alpha=alpha,
        max_windows=max_windows,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
    )
    wrapped = {f"{key}{CONFORMAL_SUFFIX}": model for key, (model, _) in fits.items()}

    scored, _ = evaluate_probabilistic_models(
        wrapped,
        test,
        horizons=tuple(cfg.data.horizons),
        fs_hz=cfg.data.fs_hz,
        alpha=alpha,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        expected_keys=list(test.realization_keys),
    )
    meta = pd.DataFrame(
        [
            {
                "model": f"{r.label}@{r.seed}{CONFORMAL_SUFFIX}",
                "label": f"{r.label}{CONFORMAL_SUFFIX}",
                "seed": r.seed,
                "deterministic": False,
                "n_params": fits[f"{r.label}@{r.seed}"][0].n_fitted_parameters,
                "fit_time_s": float("nan"),
                "best_epoch": pd.NA,
                "epochs_run": pd.NA,
                "best_val_loss": pd.NA,
                "val_loss_name": "conformal",
            }
            for r in records
        ]
    )
    scored = scored.merge(meta, on="model", validate="many_to_one")
    scored["model"] = scored["label"]
    scored["regime"] = regime
    scored = scored.drop(columns=["label"])

    widths = pd.read_csv(signal_std_source)
    widths = (
        widths[widths["regime"] == regime][["dof", "horizon_samples", "signal_std"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    before = len(scored)
    scored = scored.merge(widths, on=["dof", "horizon_samples"], validate="many_to_one")
    if len(scored) != before:
        raise ValueError(
            f"the signal_std join changed the row count from {before} to {len(scored)} at regime "
            f"{regime}"
        )

    calibration = pd.concat(
        [
            _calibration_rows(
                regime,
                key.split("@")[0],
                int(key.split("@")[1]),
                fit,
                test.target_columns,
                tuple(cfg.data.horizons),
            )
            for key, (_, fit) in fits.items()
        ],
        ignore_index=True,
    )
    return scored, calibration


def run_conformal(
    cfg: ExperimentConfig,
    corpus_root: Path,
    *,
    out_root: Path,
    regimes: Sequence[str] | None = None,
    alpha: float = 0.1,
    checkpoint_root: Path = Path("artifacts/checkpoints"),
    device: str = "cpu",
    batch_size: int = 4096,
    num_workers: int = 4,
    max_windows: int = CONFORMAL_MAX_WINDOWS,
    signal_std_source: Path = Path("results/intervals/probabilistic.csv"),
) -> dict[str, Path]:
    """Calibrate and re-score every regime, writing after each one."""
    out_root.mkdir(parents=True, exist_ok=True)
    selected = list(regimes) if regimes is not None else list(cfg.regimes)
    by_seed: list[pd.DataFrame] = []
    calibrations: list[pd.DataFrame] = []
    written: dict[str, Path] = {}
    for regime in selected:
        scored, calibration = run_regime_conformal(
            cfg,
            corpus_root,
            regime,
            alpha=alpha,
            checkpoint_root=checkpoint_root,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            max_windows=max_windows,
            signal_std_source=signal_std_source,
        )
        by_seed.append(scored)
        calibrations.append(calibration)
        per_run = pd.concat(by_seed, ignore_index=True)
        written["conformal_by_seed"] = write_table(
            per_run, out_root / CONFORMAL_ARTIFACTS["conformal_by_seed"]
        )
        aggregated = build_probabilistic_table(per_run)
        written["conformal"] = write_table(aggregated, out_root / CONFORMAL_ARTIFACTS["conformal"])
        written["calibration"] = write_table(
            pd.concat(calibrations, ignore_index=True),
            out_root / CONFORMAL_ARTIFACTS["calibration"],
        )
    return written
