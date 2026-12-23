"""Aggregation of per-run scores into results tables."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

__all__ = [
    "BASELINES_COLUMNS",
    "PROBABILISTIC_COLUMNS",
    "aggregate_over_seeds",
    "aggregate_results",
    "build_baselines_table",
    "build_probabilistic_table",
    "to_markdown",
    "width_ratio",
    "write_table",
]

# Stochastic models need at least this many seeds to be aggregated.
MIN_SEEDS = 3

BASELINES_GROUP_COLS: tuple[str, ...] = ("model", "regime", "dof", "horizon_samples")

BASELINES_METRIC_COLS: tuple[str, ...] = ("rmse", "mae", "skill", "nrmse")

BASELINES_COLUMNS: tuple[str, ...] = (
    "model",
    "regime",
    "dof",
    "horizon_samples",
    "horizon_s",
    "n_seeds",
    "deterministic",
    "n_windows",
    "rmse_mean",
    "rmse_std",
    "mae_mean",
    "mae_std",
    "rmse_persistence",
    "skill_mean",
    "skill_std",
    "skill_ci_lo",
    "skill_ci_hi",
    "signal_std",
    "nrmse_mean",
    "nrmse_std",
    "n_params",
    "fit_time_s_mean",
)

PROBABILISTIC_GROUP_COLS: tuple[str, ...] = ("model", "head", "regime", "dof", "horizon_samples")

PROBABILISTIC_METRIC_COLS: tuple[str, ...] = (
    "picp",
    "mean_interval_width",
    "width_ratio",
    "winkler",
    "crps",
    "pinball",
    "crossing_rate",
)

PROBABILISTIC_COLUMNS: tuple[str, ...] = (
    "model",
    "head",
    "regime",
    "dof",
    "horizon_samples",
    "horizon_s",
    "n_seeds",
    "deterministic",
    "n_windows",
    "n_quantiles",
    "alpha",
    "picp_mean",
    "picp_std",
    "picp_ci_lo",
    "picp_ci_hi",
    "mean_interval_width_mean",
    "mean_interval_width_std",
    "width_ratio_mean",
    "width_ratio_std",
    "signal_std",
    "winkler_mean",
    "winkler_std",
    "crps_mean",
    "crps_std",
    "pinball_mean",
    "pinball_std",
    "crossing_rate_mean",
    "crossing_rate_std",
    "n_params",
    "val_loss_name",
    "fit_time_s_mean",
)


def write_table(df: pd.DataFrame, path: Path) -> Path:
    """Write a results table to CSV."""
    if df.empty:
        raise ValueError(f"refusing to write an empty table to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _metric_columns(df: pd.DataFrame, group_cols: Sequence[str]) -> tuple[str, ...]:
    """Infer the numeric columns to aggregate."""
    excluded = {*group_cols, "seed"}
    return tuple(
        name
        for name in df.columns
        if name not in excluded
        and pd.api.types.is_numeric_dtype(df[name])
        and not pd.api.types.is_bool_dtype(df[name])
    )


def _carry_constant_columns(
    df: pd.DataFrame, group_cols: Sequence[str], handled: Sequence[str]
) -> pd.DataFrame:
    """Carry through columns that are constant within every group."""
    keys = list(group_cols)
    skip = {*keys, *handled, "seed"}
    candidates = [name for name in df.columns if name not in skip]
    grouped = df.groupby(keys, as_index=False, sort=False)
    carried = grouped[keys].first()
    for name in candidates:
        counts = df.groupby(keys, sort=False)[name].nunique(dropna=False)
        if bool((counts <= 1).all()):
            carried = carried.merge(grouped[[*keys, name]].first(), on=keys, validate="one_to_one")
    return carried


def aggregate_over_seeds(
    df: pd.DataFrame,
    group_cols: tuple[str, ...],
    *,
    metric_cols: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Collapse per-seed rows into mean and standard deviation."""
    if "seed" not in df.columns:
        raise ValueError("df has no 'seed' column; per-seed aggregation needs one")
    missing = [name for name in group_cols if name not in df.columns]
    if missing:
        raise ValueError(f"group columns {missing} are not in the frame: {list(df.columns)}")
    if df.empty:
        raise ValueError("cannot aggregate an empty frame")
    keys = list(group_cols)
    seeds = df.groupby(keys, sort=False)["seed"].nunique()
    thin = seeds[seeds < MIN_SEEDS]
    if not thin.empty:
        raise ValueError(f"{len(thin)} group(s) carry fewer than {MIN_SEEDS} seeds")
    metrics = _metric_columns(df, keys) if metric_cols is None else metric_cols
    absent = [name for name in metrics if name not in df.columns]
    if absent:
        raise ValueError(f"metric columns {absent} are not in the frame")
    grouped = df.groupby(keys, as_index=False, sort=False)
    out = grouped[keys].first()
    for name in metrics:
        stats = df.groupby(keys, sort=False)[name].agg(["mean", "std"]).reset_index()
        stats = stats.rename(columns={"mean": f"{name}_mean", "std": f"{name}_std"})
        out = out.merge(stats, on=keys, validate="one_to_one")
    out = out.merge(seeds.rename("n_seeds").reset_index(), on=keys, validate="one_to_one")
    carried = _carry_constant_columns(df, keys, metrics)
    if len(carried.columns) > len(keys):
        out = out.merge(carried, on=keys, validate="one_to_one")
    return out


def aggregate_results(
    df: pd.DataFrame,
    group_cols: tuple[str, ...],
    *,
    metric_cols: tuple[str, ...],
    deterministic_col: str = "deterministic",
) -> pd.DataFrame:
    """Aggregate a mixed table of deterministic and stochastic runs."""
    if deterministic_col not in df.columns:
        raise ValueError(f"df has no {deterministic_col!r} column")
    flag = df[deterministic_col].astype(bool)
    parts: list[pd.DataFrame] = []
    if bool((~flag).any()):
        parts.append(aggregate_over_seeds(df.loc[~flag], group_cols, metric_cols=metric_cols))
    if bool(flag.any()):
        parts.append(_passthrough_deterministic(df.loc[flag], group_cols, metric_cols))
    return pd.concat(parts, ignore_index=True)


def _passthrough_deterministic(
    df: pd.DataFrame, group_cols: Sequence[str], metric_cols: Sequence[str]
) -> pd.DataFrame:
    """Pass deterministic rows through with `n_seeds = 1` and a NaN std."""
    keys = list(group_cols)
    for name in metric_cols:
        spread = df.groupby(keys, sort=False)[name].nunique(dropna=False)
        inconsistent = spread[spread > 1]
        if not inconsistent.empty:
            raise ValueError(
                f"{len(inconsistent)} deterministic group(s) hold more than one distinct {name!r}"
            )
    grouped = df.groupby(keys, as_index=False, sort=False)
    out = grouped[keys].first()
    for name in metric_cols:
        first = grouped[[*keys, name]].first().rename(columns={name: f"{name}_mean"})
        out = out.merge(first, on=keys, validate="one_to_one")
        out[f"{name}_std"] = np.nan
    out["n_seeds"] = 1
    carried = _carry_constant_columns(df, keys, metric_cols)
    if len(carried.columns) > len(keys):
        out = out.merge(carried, on=keys, validate="one_to_one")
    return out


def build_baselines_table(by_seed: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-run accuracy to mean and std over seeds."""
    required = {
        *BASELINES_GROUP_COLS,
        "horizon_s",
        "seed",
        "deterministic",
        "n_windows",
        "rmse_persistence",
        "signal_std",
        "skill_ci_lo",
        "skill_ci_hi",
        "n_params",
        "fit_time_s",
        *BASELINES_METRIC_COLS,
    }
    missing = sorted(required - set(by_seed.columns))
    if missing:
        raise ValueError(f"by_seed is missing columns {missing}")
    keys = list(BASELINES_GROUP_COLS)
    for name in ("rmse_persistence", "signal_std", "n_windows"):
        spread = by_seed.groupby(keys, sort=False)[name].nunique(dropna=False)
        varying = spread[spread > 1]
        if not varying.empty:
            raise ValueError(f"{name!r} varies between the runs of {len(varying)} cell(s)")
    aggregated = aggregate_results(by_seed, BASELINES_GROUP_COLS, metric_cols=BASELINES_METRIC_COLS)
    carried = by_seed.groupby(keys, as_index=False, sort=False).agg(
        horizon_s=("horizon_s", "first"),
        deterministic=("deterministic", "first"),
        n_windows=("n_windows", "first"),
        rmse_persistence=("rmse_persistence", "first"),
        # Envelope over seeds, not the mean.
        skill_ci_lo=("skill_ci_lo", "min"),
        skill_ci_hi=("skill_ci_hi", "max"),
        n_params=("n_params", "first"),
        fit_time_s_mean=("fit_time_s", "mean"),
    )
    aggregated = aggregated.drop(
        columns=[c for c in carried.columns if c not in keys and c in aggregated.columns]
    )
    out = aggregated.merge(carried, on=keys, validate="one_to_one")
    return out[list(BASELINES_COLUMNS)].sort_values(
        ["regime", "model", "dof", "horizon_samples"], ignore_index=True
    )


def width_ratio(mean_width: pd.Series, signal_std: pd.Series, alpha: pd.Series) -> pd.Series:
    """Express interval width as a fraction of an unconditional interval's width."""
    std = np.asarray(signal_std, dtype=np.float64)
    if not np.all(np.isfinite(std)) or np.any(std <= 0.0):
        raise ValueError(
            "signal_std must be finite and strictly positive to normalise an interval width"
        )
    z = norm.ppf(1.0 - np.asarray(alpha, dtype=np.float64) / 2.0)
    return pd.Series(
        np.asarray(mean_width, dtype=np.float64) / (2.0 * z * std),
        index=mean_width.index,
        dtype=float,
    )


def build_probabilistic_table(by_seed: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-run interval scores to mean and std over seeds."""
    derived = {"width_ratio"}
    required = {
        *PROBABILISTIC_GROUP_COLS,
        "horizon_s",
        "seed",
        "deterministic",
        "n_windows",
        "n_quantiles",
        "alpha",
        "signal_std",
        "picp_ci_lo",
        "picp_ci_hi",
        "n_params",
        "val_loss_name",
        "fit_time_s",
        *(set(PROBABILISTIC_METRIC_COLS) - derived),
    }
    missing = sorted(required - set(by_seed.columns))
    if missing:
        raise ValueError(f"by_seed is missing columns {missing}")

    frame = by_seed.copy()
    frame["width_ratio"] = width_ratio(
        frame["mean_interval_width"], frame["signal_std"], frame["alpha"]
    )
    keys = list(PROBABILISTIC_GROUP_COLS)
    for name in ("signal_std", "n_windows", "n_quantiles", "alpha"):
        spread = frame.groupby(keys, sort=False)[name].nunique(dropna=False)
        varying = spread[spread > 1]
        if not varying.empty:
            raise ValueError(f"{name!r} varies between the runs of {len(varying)} cell(s)")

    aggregated = aggregate_results(
        frame, PROBABILISTIC_GROUP_COLS, metric_cols=PROBABILISTIC_METRIC_COLS
    )
    carried = frame.groupby(keys, as_index=False, sort=False).agg(
        horizon_s=("horizon_s", "first"),
        deterministic=("deterministic", "first"),
        n_windows=("n_windows", "first"),
        n_quantiles=("n_quantiles", "first"),
        alpha=("alpha", "first"),
        signal_std=("signal_std", "first"),
        # Envelope over seeds, not the mean.
        picp_ci_lo=("picp_ci_lo", "min"),
        picp_ci_hi=("picp_ci_hi", "max"),
        n_params=("n_params", "first"),
        val_loss_name=("val_loss_name", "first"),
        fit_time_s_mean=("fit_time_s", "mean"),
    )
    aggregated = aggregated.drop(
        columns=[c for c in carried.columns if c not in keys and c in aggregated.columns]
    )
    merged = aggregated.merge(carried, on=keys, validate="one_to_one")
    ordered = merged.sort_values(
        ["regime", "model", "head", "dof", "horizon_samples"], kind="stable"
    ).reset_index(drop=True)
    return ordered[list(PROBABILISTIC_COLUMNS)]


def to_markdown(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    """Render a results table as a GitHub-flavoured Markdown table."""
    if len(df.columns) == 0:
        raise ValueError("cannot render a table with no columns")

    def cell(value: object) -> str:
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, float | np.floating):
            return "n/a" if np.isnan(float(value)) else float_fmt.format(float(value))
        return str(value)

    header = [str(name) for name in df.columns]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)
