"""Experiment driver: fit (or load) every model of a config and write its result tables."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import torch

from dmf.config import ExperimentConfig, ModelConfig
from dmf.data.dataset import DeckMotionDataset, make_dataloader
from dmf.data.splits import build_split, load_manifest
from dmf.data.windows import WindowSpec, window_spec_from_config
from dmf.eval.prob_runner import evaluate_probabilistic_models
from dmf.eval.quiescence_runner import evaluate_quiescence, summarize_quiescence
from dmf.eval.runner import (
    EvalAccumulator,
    evaluate_models,
    paired_skill_difference_ci,
    per_cell_metrics,
)
from dmf.eval.tables import build_baselines_table, build_probabilistic_table, write_table
from dmf.models.base import BaseForecaster
from dmf.models.dlinear_ols import DLinearOLS
from dmf.models.heads import point_view
from dmf.models.persistence import DampedPersistence
from dmf.models.residual_interval import EmpiricalResidualInterval
from dmf.train.closed_form import (
    TrainingMoments,
    accumulate_training_moments,
    fit_ar,
    fit_damped_persistence,
    fit_dlinear_ols,
    fit_residual_interval,
)
from dmf.train.loop import fit, set_seed
from dmf.train.losses import resolve_loss
from dmf.train.registry import MODEL_REGISTRY, build_model

__all__ = [
    "PAIRED_CONTRASTS",
    "PERSISTENCE_LABEL",
    "RunRecord",
    "load_or_fit",
    "resolve_checkpoint",
    "run_experiment",
]

# Label of the reference model.
PERSISTENCE_LABEL = "persistence"

# Which objective `best_val_loss` reports, by head kind.
VAL_LOSS_NAMES: dict[str, str] = {
    "point": "mse",
    "quantile": "pinball",
    "gaussian": "gaussian_nll",
}

# Nominal miscoverage of the scored intervals.
INTERVAL_ALPHA = 0.1

# Joins label and seed in the per-run key "<label>@<seed>".
RUN_KEY_SEP = "@"

# Realization bootstrap behind the skill intervals and the paired contrasts.
BOOTSTRAP_N_BOOT = 1000
BOOTSTRAP_CI_LEVEL = 0.95
BOOTSTRAP_SEED = 0

# Baselines every deep model is contrasted with in `paired_contrasts.csv`.
CONTRAST_BASELINES: tuple[str, ...] = (
    "ar20",
    "dlinear_ols",
    "damped_persistence",
    "window_mean",
)

CONTRAST_DEEP_MODELS: tuple[str, ...] = ("tcn", "transformer", "lstm")

PAIRED_CONTRASTS: tuple[tuple[str, str], ...] = tuple(
    (deep, baseline) for deep in CONTRAST_DEEP_MODELS for baseline in CONTRAST_BASELINES
) + (("dlinear", "dlinear_ols"),)

PAIRED_CONTRAST_COLUMNS: tuple[str, ...] = (
    "regime",
    "model_a",
    "model_b",
    "seed",
    "dof",
    "horizon_samples",
    "horizon_s",
    "skill_diff",
    "ci_lo",
    "ci_hi",
    "n_realizations",
    "n_boot",
    "ci_level",
    "bootstrap_seed",
)


@dataclass(frozen=True)
class RunRecord:
    """One fitted model instance, ready to be scored."""

    label: str
    seed: int
    model: BaseForecaster
    deterministic: bool
    n_params: int
    fit_time_s: float
    best_epoch: int | None = None
    epochs_run: int | None = None
    best_val_loss: float | None = None
    val_loss_name: str | None = None


def _instantiate(
    cfg: ModelConfig,
    spec: WindowSpec,
    n_in: int,
    n_out: int,
    seed: int,
    *,
    revin: bool = False,
) -> BaseForecaster:
    """Build one model, seeding first so that a random initialisation is reproducible."""
    set_seed(seed)
    return build_model(cfg, spec, n_in, n_out, revin=revin)


def _fit_one(
    cfg: ModelConfig,
    *,
    spec: WindowSpec,
    train: DeckMotionDataset,
    val: DeckMotionDataset,
    experiment: ExperimentConfig,
    moments_holder: dict[str, TrainingMoments],
    device: str,
    checkpoint_dir: Path,
) -> list[RunRecord]:
    """Fit one configured model, one record per seed."""
    n_in = len(train.input_columns)
    n_out = len(train.target_columns)
    kind = MODEL_REGISTRY[cfg.name].FIT_KIND

    if kind == "none":
        model = _instantiate(
            cfg, spec, n_in, n_out, experiment.seeds[0], revin=experiment.data.revin
        )
        model.eval()
        return [RunRecord(cfg.label, 0, model, True, model.n_fitted_parameters, 0.0)]

    if kind == "closed_form":
        moments = _moments(moments_holder, train, experiment)
        common = {
            "lookback": spec.lookback,
            "n_input_channels": n_in,
            "n_target_channels": n_out,
        }
        if issubclass(MODEL_REGISTRY[cfg.name], DampedPersistence):
            model, decay_report = fit_damped_persistence(
                moments, fs_hz=experiment.data.fs_hz, channels=train.target_columns, **common
            )
            return [
                RunRecord(
                    cfg.label,
                    0,
                    model,
                    True,
                    decay_report.n_fitted_parameters,
                    decay_report.fit_time_s,
                )
            ]
        if issubclass(MODEL_REGISTRY[cfg.name], EmpiricalResidualInterval):
            interval_model, interval_report = fit_residual_interval(
                moments,
                val,
                kernel_size=int(cfg.params["kernel_size"]),
                ridge=float(cfg.params.get("ridge", 0.0)),
                n_quantiles=len(cfg.quantiles),
                num_workers=experiment.train.num_workers,
                **common,
            )
            return [
                RunRecord(
                    cfg.label,
                    0,
                    interval_model,
                    True,
                    interval_report.n_fitted_parameters,
                    interval_report.fit_time_s,
                )
            ]
        if issubclass(MODEL_REGISTRY[cfg.name], DLinearOLS):
            ols_model, ols_report = fit_dlinear_ols(
                moments,
                kernel_size=int(cfg.params["kernel_size"]),
                ridge=float(cfg.params.get("ridge", 0.0)),
                **common,
            )
            return [
                RunRecord(
                    cfg.label,
                    0,
                    ols_model,
                    True,
                    ols_report.n_fitted_parameters,
                    ols_report.fit_time_s,
                )
            ]
        used = cfg.params.get("n_input_used")
        ar_model, ar_report = fit_ar(
            moments,
            order=int(cfg.params["order"]),
            ridge=float(cfg.params.get("ridge", 0.0)),
            n_input_used=None if used is None else int(used),
            **common,
        )
        return [
            RunRecord(
                cfg.label, 0, ar_model, True, ar_report.n_fitted_parameters, ar_report.fit_time_s
            )
        ]

    if kind != "sgd":
        raise ValueError(f"model {cfg.label!r} declares unknown FIT_KIND {kind!r}")

    records: list[RunRecord] = []
    train_loader = make_dataloader(
        train,
        batch_size=experiment.train.batch_size,
        shuffle=True,
        num_workers=experiment.train.num_workers,
        seed=0,
    )
    val_loader = make_dataloader(
        val,
        batch_size=max(experiment.train.batch_size, 1024),
        shuffle=False,
        num_workers=experiment.train.num_workers,
        seed=0,
    )
    loss_fn = resolve_loss(cfg.head, cfg.quantiles)
    for seed in experiment.seeds:
        model = _instantiate(cfg, spec, n_in, n_out, seed, revin=experiment.data.revin).to(device)
        result = fit(
            model,
            train_loader,
            val_loader,
            experiment.train,
            seed,
            checkpoint_dir,
            loss_fn=loss_fn,
            # The label, not the class name: head variants of one class share a class name.
            label=cfg.label,
        )
        model.eval()
        records.append(
            RunRecord(
                cfg.label,
                seed,
                model,
                False,
                model.n_fitted_parameters,
                result.wall_time_s,
                best_epoch=result.best_epoch,
                epochs_run=result.epochs_run,
                best_val_loss=result.best_val_loss,
                val_loss_name=VAL_LOSS_NAMES[cfg.head],
            )
        )
    return records


def resolve_checkpoint(checkpoint_dir: Path, cfg: ModelConfig, seed: int) -> Path:
    """Locate the best-epoch weights of one run, named by label or by class."""
    stems = [cfg.label or cfg.name]
    class_stem = MODEL_REGISTRY[cfg.name].__name__.lower()
    if class_stem not in stems:
        stems.append(class_stem)
    candidates = [checkpoint_dir / f"{stem}_seed{seed}.pt" for stem in stems]
    present = [path for path in candidates if path.is_file()]
    if not present:
        raise FileNotFoundError(f"no checkpoint for model {cfg.label or cfg.name!r} at seed {seed}")
    if len(present) > 1:
        raise ValueError(
            f"ambiguous checkpoints for model {cfg.label or cfg.name!r} at seed {seed}: "
            f"{[str(path) for path in present]} both exist"
        )
    return present[0]


def load_or_fit(
    cfg: ModelConfig,
    *,
    spec: WindowSpec,
    train: DeckMotionDataset,
    val: DeckMotionDataset,
    experiment: ExperimentConfig,
    moments_holder: dict[str, TrainingMoments],
    device: str,
    checkpoint_dir: Path,
) -> list[RunRecord]:
    """Load the SGD models from checkpoints; re-solve the closed-form ones."""
    kind = MODEL_REGISTRY[cfg.name].FIT_KIND
    if kind != "sgd":
        return _fit_one(
            cfg,
            spec=spec,
            train=train,
            val=val,
            experiment=experiment,
            moments_holder=moments_holder,
            device=device,
            checkpoint_dir=checkpoint_dir,
        )

    n_in = len(train.input_columns)
    n_out = len(train.target_columns)
    records: list[RunRecord] = []
    for seed in experiment.seeds:
        model = _instantiate(cfg, spec, n_in, n_out, seed, revin=experiment.data.revin)
        state = torch.load(
            resolve_checkpoint(checkpoint_dir, cfg, seed), map_location="cpu", weights_only=True
        )
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        records.append(
            RunRecord(
                cfg.label,
                seed,
                model,
                False,
                model.n_fitted_parameters,
                float("nan"),
                val_loss_name=VAL_LOSS_NAMES[cfg.head],
            )
        )
    return records


def _moments(
    holder: dict[str, TrainingMoments], train: DeckMotionDataset, experiment: ExperimentConfig
) -> TrainingMoments:
    """Return the regime's training moments, accumulating them at most once."""
    if "moments" not in holder:
        holder["moments"] = accumulate_training_moments(
            train,
            max_order=_max_order(experiment),
            num_workers=experiment.train.num_workers,
            decompose_kernel=_decompose_kernel(experiment),
        )
    return holder["moments"]


def _max_order(experiment: ExperimentConfig) -> int:
    """Return the largest AR order any configured model asks for, samples."""
    orders = [int(m.params["order"]) for m in experiment.models if "order" in m.params]
    return max(orders, default=1)


def _decompose_kernel(experiment: ExperimentConfig) -> int | None:
    """Return the trend kernel the closed-form DLinear needs, samples, or None."""
    kernels = {
        int(m.params["kernel_size"])
        for m in experiment.models
        if issubclass(MODEL_REGISTRY[m.name], (DLinearOLS, EmpiricalResidualInterval))
        and "kernel_size" in m.params
    }
    if len(kernels) > 1:
        raise ValueError(
            f"closed-form DLinear configs ask for different kernel sizes {sorted(kernels)}"
        )
    return kernels.pop() if kernels else None


def _split_run_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Split a composite `"<label>@<seed>"` model column into `model` and `seed`."""
    keys = frame["model"].astype(str)
    composite = keys.str.contains(RUN_KEY_SEP, regex=False)
    if not bool(composite.all()):
        bad = sorted(set(keys[~composite]))
        raise ValueError(f"model column holds {bad} without the {RUN_KEY_SEP!r} run-key separator")
    parts = keys.str.rsplit(RUN_KEY_SEP, n=1, expand=True)
    out = frame.copy()
    out["model"] = parts[0]
    out.insert(list(frame.columns).index("model") + 1, "seed", parts[1].astype(int))
    return out


def _runs_by_label(
    accumulators: Mapping[str, EvalAccumulator],
) -> dict[str, dict[int, EvalAccumulator]]:
    """Group a scoring pass's accumulators by bare label, keyed by training seed."""
    grouped: dict[str, dict[int, EvalAccumulator]] = {}
    for key, accumulator in accumulators.items():
        label, separator, seed = key.rpartition(RUN_KEY_SEP)
        if not separator:
            raise ValueError(
                f"accumulator key {key!r} carries no {RUN_KEY_SEP!r} run-key separator"
            )
        grouped.setdefault(label, {})[int(seed)] = accumulator
    return grouped


def _pair_seeds(
    label_a: str, seeds_a: Sequence[int], label_b: str, seeds_b: Sequence[int]
) -> list[tuple[int, int, int]]:
    """Pair runs seed by seed; a single deterministic run is paired with every seed."""
    left = sorted(seeds_a)
    right = sorted(seeds_b)
    if left == right:
        return [(seed, seed, seed) for seed in left]
    if len(right) == 1:
        return [(seed, seed, right[0]) for seed in left]
    if len(left) == 1:
        return [(seed, left[0], seed) for seed in right]
    raise ValueError(
        f"cannot pair {label_a!r} (seeds {left}) with {label_b!r} (seeds {right}): the seed "
        f"sets differ and neither side is a single deterministic run, so seed-by-seed "
        f"pairing is undefined"
    )


def _contrast_frame(
    accumulators: Mapping[str, EvalAccumulator],
    *,
    regime: str,
    dof_names: Sequence[str],
    horizons: tuple[int, ...],
    fs_hz: float,
    persistence_key: str,
    contrasts: Sequence[tuple[str, str]] = PAIRED_CONTRASTS,
    n_boot: int = BOOTSTRAP_N_BOOT,
    ci_level: float = BOOTSTRAP_CI_LEVEL,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Compute the paired skill-difference intervals for one regime."""
    if persistence_key not in accumulators:
        raise ValueError(
            f"persistence_key {persistence_key!r} is not among the scored runs "
            f"{sorted(accumulators)}"
        )
    reference = accumulators[persistence_key]
    by_label = _runs_by_label(accumulators)
    rows: list[dict[str, object]] = []
    for label_a, label_b in contrasts:
        if label_a not in by_label or label_b not in by_label:
            continue
        runs_a = by_label[label_a]
        runs_b = by_label[label_b]
        pairing = _pair_seeds(label_a, list(runs_a), label_b, list(runs_b))
        for row_seed, seed_a, seed_b in pairing:
            difference, lo, hi = paired_skill_difference_ci(
                runs_a[seed_a].sse,
                runs_b[seed_b].sse,
                reference.sse,
                horizons=horizons,
                n_boot=n_boot,
                ci_level=ci_level,
                seed=bootstrap_seed,
            )
            for channel, dof in enumerate(dof_names):
                for index, horizon in enumerate(horizons):
                    rows.append(
                        {
                            "regime": regime,
                            "model_a": label_a,
                            "model_b": label_b,
                            "seed": row_seed,
                            "dof": dof,
                            "horizon_samples": horizon,
                            "horizon_s": horizon / fs_hz,
                            # skill(a) - skill(b): positive means model_a is better.
                            "skill_diff": float(difference[index, channel]),
                            "ci_lo": float(lo[index, channel]),
                            "ci_hi": float(hi[index, channel]),
                            "n_realizations": runs_a[seed_a].n_keys,
                            "n_boot": n_boot,
                            "ci_level": ci_level,
                            "bootstrap_seed": bootstrap_seed,
                        }
                    )
    return pd.DataFrame(rows, columns=list(PAIRED_CONTRAST_COLUMNS))


def _run_metadata(records: Sequence[RunRecord]) -> pd.DataFrame:
    """Build the per-run columns joined onto every metric row."""
    return pd.DataFrame(
        [
            {
                "model": f"{r.label}{RUN_KEY_SEP}{r.seed}",
                "label": r.label,
                "seed": r.seed,
                "deterministic": r.deterministic,
                "n_params": r.n_params,
                "fit_time_s": r.fit_time_s,
                "best_epoch": r.best_epoch,
                "epochs_run": r.epochs_run,
                "best_val_loss": r.best_val_loss,
                "val_loss_name": r.val_loss_name,
            }
            for r in records
        ]
    )


def _join_metadata(table: pd.DataFrame, meta: pd.DataFrame, regime: str) -> pd.DataFrame:
    """Replace the run key by label and seed, and add the regime."""
    joined = table.merge(meta, on="model", validate="many_to_one")
    joined["model"] = joined["label"]
    joined["regime"] = regime
    return joined.drop(columns=["label"])


def run_experiment(
    cfg: ExperimentConfig,
    corpus_root: Path,
    *,
    results_dir: Path = Path("results"),
    seeds: Sequence[int] | None = None,
    regimes: Sequence[str] | None = None,
    device: str = "cpu",
    checkpoint_root: Path = Path("artifacts/checkpoints"),
    from_checkpoints: bool = False,
    with_quiescence: bool = False,
    batch_size: int = 4096,
) -> pd.DataFrame:
    """Fit or load every model on every regime, score the test split and write the tables.

    Tables are rewritten after each regime, so an interrupted run keeps the finished ones.
    """
    labels = [m.label for m in cfg.models]
    if PERSISTENCE_LABEL not in labels:
        raise ValueError(
            f"experiment {cfg.name!r} has no {PERSISTENCE_LABEL!r} model, the skill-score "
            f"reference. Configured models: {labels}"
        )
    experiment = cfg if seeds is None else replace(cfg, seeds=tuple(int(s) for s in seeds))
    chosen = tuple(regimes) if regimes is not None else experiment.regimes
    data_cfg = experiment.data
    num_workers = experiment.train.num_workers
    spec = window_spec_from_config(data_cfg)
    manifest = load_manifest(corpus_root)
    reference = f"{PERSISTENCE_LABEL}{RUN_KEY_SEP}0"
    get_models = load_or_fit if from_checkpoints else _fit_one

    parts: dict[str, list[pd.DataFrame]] = {}
    for regime in chosen:
        split = build_split(manifest, regime)
        train = DeckMotionDataset(corpus_root, split, "train", data_cfg, spec)
        stats = train.norm_stats
        val = DeckMotionDataset(corpus_root, split, "val", data_cfg, spec, stats=stats)
        test = DeckMotionDataset(corpus_root, split, "test", data_cfg, spec, stats=stats)
        holder: dict[str, TrainingMoments] = {}

        records: list[RunRecord] = []
        for model_cfg in experiment.models:
            records.extend(
                get_models(
                    model_cfg,
                    spec=spec,
                    train=train,
                    val=val,
                    experiment=experiment,
                    moments_holder=holder,
                    device=device,
                    checkpoint_dir=checkpoint_root / experiment.name / regime,
                )
            )
        keyed = {f"{r.label}{RUN_KEY_SEP}{r.seed}": r.model for r in records}
        meta = _run_metadata(records)

        # Accuracy: probabilistic models enter through their median or Gaussian mean.
        table, accumulators = evaluate_models(
            {k: (m if m.head_kind == "point" else point_view(m)) for k, m in keyed.items()},
            test,
            persistence_key=reference,
            horizons=data_cfg.horizons,
            fs_hz=data_cfg.fs_hz,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
            n_boot=BOOTSTRAP_N_BOOT,
            ci_level=BOOTSTRAP_CI_LEVEL,
            bootstrap_seed=BOOTSTRAP_SEED,
        )
        scored = _join_metadata(table, meta, regime)
        parts.setdefault("baselines_by_seed", []).append(scored)

        cells = per_cell_metrics(
            accumulators,
            test,
            persistence_key=reference,
            horizons=data_cfg.horizons,
            fs_hz=data_cfg.fs_hz,
        )
        cells["regime"] = regime
        parts.setdefault("baselines_by_cell", []).append(_split_run_keys(cells))

        contrast = _contrast_frame(
            accumulators,
            regime=regime,
            dof_names=test.target_columns,
            horizons=data_cfg.horizons,
            fs_hz=data_cfg.fs_hz,
            persistence_key=reference,
        )
        if not contrast.empty:
            parts.setdefault("paired_contrasts", []).append(contrast)

        # Intervals.
        prob_models = {k: m for k, m in keyed.items() if m.head_kind != "point"}
        if prob_models:
            prob_table, _ = evaluate_probabilistic_models(
                prob_models,
                test,
                horizons=data_cfg.horizons,
                fs_hz=data_cfg.fs_hz,
                alpha=INTERVAL_ALPHA,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
                n_boot=BOOTSTRAP_N_BOOT,
                ci_level=BOOTSTRAP_CI_LEVEL,
                bootstrap_seed=BOOTSTRAP_SEED,
                expected_keys=list(test.realization_keys),
            )
            cell_keys = ["model", "seed", "dof", "horizon_samples"]
            parts.setdefault("probabilistic_by_seed", []).append(
                _join_metadata(prob_table, meta, regime).merge(
                    scored[[*cell_keys, "signal_std"]], on=cell_keys, validate="one_to_one"
                )
            )

        if with_quiescence:
            events, _ = evaluate_quiescence(
                keyed,
                test,
                fs_hz=data_cfg.fs_hz,
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
            )
            parts.setdefault("quiescence_by_cell", []).append(_split_detector_keys(events))

        _write_tables(parts, results_dir)
    return pd.concat(parts["baselines_by_seed"], ignore_index=True)


def _write_tables(parts: Mapping[str, Sequence[pd.DataFrame]], results_dir: Path) -> None:
    """Write the per-run tables and their aggregates."""
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}
    tables["baselines"] = build_baselines_table(tables["baselines_by_seed"])
    training = tables["baselines_by_seed"].dropna(subset=["epochs_run"])
    if not training.empty:
        tables["training"] = training.drop_duplicates(["model", "seed", "regime"])[
            ["model", "regime", "seed", "best_epoch", "epochs_run", "best_val_loss", "fit_time_s"]
        ]
    if "probabilistic_by_seed" in tables:
        tables["probabilistic"] = build_probabilistic_table(tables["probabilistic_by_seed"])
    if "quiescence_by_cell" in tables:
        tables["quiescence"] = summarize_quiescence(tables["quiescence_by_cell"])
    for name, table in tables.items():
        write_table(table, results_dir / f"{name}.csv")


def _split_detector_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Split run keys in a quiescence table; the reference detectors get train_seed -1."""
    parts = frame["model"].astype(str).str.partition(RUN_KEY_SEP)
    out = frame.copy()
    out["model"] = parts[0]
    seeds = parts[2].replace("", "-1").astype(int)
    out.insert(list(frame.columns).index("model") + 1, "train_seed", seeds)
    return out
