"""One evaluation pass that scores every model on identical windows."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from dmf.data.dataset import DeckMotionDataset, make_dataloader
from dmf.data.normalize import invert_norm, is_train_partition
from dmf.eval.metrics import METRIC_COLUMNS, metrics_table_from_sums
from dmf.models.base import ForecastModel
from dmf.typedefs import FloatArray

__all__ = [
    "CELL_COLUMNS",
    "EvalAccumulator",
    "bootstrap_skill_ci",
    "evaluate_models",
    "paired_skill_difference_ci",
    "per_cell_metrics",
]

# Grid axes a realization key can be broken out by, in `RealizationKey` order minus the seed.
CELL_COLUMNS: tuple[str, ...] = ("vessel", "ss", "heading_deg", "speed_kn")

# Index of each cell axis within a `RealizationKey`.
_KEY_FIELD_INDEX: dict[str, int] = {"ss": 0, "heading_deg": 1, "speed_kn": 2, "vessel": 3}


@dataclass(frozen=True)
class EvalAccumulator:
    """Per-realization error sums for one model over one partition."""

    sse: Tensor
    sae: Tensor
    sy: Tensor
    syy: Tensor
    n_per_key: Tensor

    @property
    def n_windows(self) -> int:
        """Total windows scored, summed over realizations."""
        return int(self.n_per_key.sum().item())

    @property
    def n_keys(self) -> int:
        """Number of realizations scored."""
        return int(self.n_per_key.shape[0])

    def totals(self) -> tuple[FloatArray, FloatArray]:
        """Reduce over realizations."""
        return (
            self.sse.sum(dim=0).numpy().astype(np.float64),
            self.sae.sum(dim=0).numpy().astype(np.float64),
        )

    def target_totals(self) -> tuple[FloatArray, FloatArray]:
        """Reduce the target sums over realizations."""
        return (
            self.sy.sum(dim=0).numpy().astype(np.float64),
            self.syy.sum(dim=0).numpy().astype(np.float64),
        )


def _empty_accumulator(
    n_keys: int,
    max_horizon: int,
    n_targets: int,
    *,
    target_sums: tuple[Tensor, Tensor] | None = None,
) -> EvalAccumulator:
    """Allocate a zeroed accumulator."""
    shape = (n_keys, max_horizon, n_targets)
    if target_sums is None:
        sy = torch.zeros(shape, dtype=torch.float64)
        syy = torch.zeros(shape, dtype=torch.float64)
    else:
        sy, syy = target_sums
        for name, tensor in (("sy", sy), ("syy", syy)):
            if tuple(tensor.shape) != shape or tensor.dtype != torch.float64:
                raise ValueError(
                    f"target_sums[{name!r}] has shape {tuple(tensor.shape)} and dtype "
                    f"{tensor.dtype}, expected {shape} and torch.float64"
                )
    return EvalAccumulator(
        sse=torch.zeros(shape, dtype=torch.float64),
        sae=torch.zeros(shape, dtype=torch.float64),
        sy=sy,
        syy=syy,
        n_per_key=torch.zeros((n_keys,), dtype=torch.int64),
    )


def _key_index(offset: int, batch: int, windows_per_realization: int) -> Tensor:
    """Map a contiguous run of window indices onto realization indices."""
    return torch.arange(offset, offset + batch, dtype=torch.int64) // windows_per_realization


def _check_norm_provenance(dataset: DeckMotionDataset) -> None:
    """Refuse to score a partition whose normalisation scale has the wrong provenance."""
    label = dataset.norm_stats.fitted_on
    if not is_train_partition(label):
        raise ValueError(
            f"the dataset's normalisation statistics record fitted_on={label!r}, which is not a "
            "training partition"
        )
    parts = label.split("/")
    if len(parts) != 2:
        raise ValueError(
            f"the dataset's normalisation statistics record fitted_on={label!r}, which does not "
            "have the '<regime>/train' shape that dmf.data.dataset.DeckMotionDataset writes"
        )
    if parts[0] != dataset.regime:
        raise ValueError(
            f"the dataset holds the {dataset.regime!r} regime but its normalisation statistics "
            f"record fitted_on={label!r}"
        )


def evaluate_models(
    models: Mapping[str, ForecastModel],
    dataset: DeckMotionDataset,
    *,
    persistence_key: str,
    horizons: tuple[int, ...],
    fs_hz: float,
    batch_size: int = 4096,
    num_workers: int = 4,
    device: str = "cpu",
    n_boot: int = 1000,
    ci_level: float = 0.95,
    bootstrap_seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, EvalAccumulator]]:
    """Score every model on identical windows in one pass over the partition."""
    if not models:
        raise ValueError("models is empty; there is nothing to evaluate")
    if persistence_key not in models:
        raise ValueError(
            f"persistence_key {persistence_key!r} is not among the models {sorted(models)}"
        )
    _check_norm_provenance(dataset)
    spec = dataset.window_spec
    dof_names = tuple(dataset.target_columns)
    n_targets = len(dof_names)
    n_keys = len(dataset.realization_keys)
    per_realization = dataset.windows_per_realization
    if n_keys * per_realization != len(dataset):
        raise RuntimeError(
            f"dataset reports {len(dataset)} windows but {n_keys} realizations x {per_realization} "
            f"windows each is {n_keys * per_realization}"
        )

    stats = dataset.norm_stats.subset(dof_names)
    # The targets do not depend on the model, so their sums are shared by all accumulators.
    target_shape = (n_keys, spec.max_horizon, n_targets)
    target_sy = torch.zeros(target_shape, dtype=torch.float64)
    target_syy = torch.zeros(target_shape, dtype=torch.float64)
    accumulators = {
        name: _empty_accumulator(
            n_keys, spec.max_horizon, n_targets, target_sums=(target_sy, target_syy)
        )
        for name in models
    }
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
            for x, y, window_mean in loader:
                batch = int(y.shape[0])
                keys = _key_index(offset, batch, per_realization)
                target = y.double()
                target_sy.index_add_(0, keys, target)
                target_syy.index_add_(0, keys, target.square())
                mean = window_mean.double()
                inputs = x.to(torch_device)
                for name, model in models.items():
                    raw = model.forward(inputs)
                    if tuple(raw.shape) != (batch, spec.max_horizon, n_targets):
                        raise ValueError(
                            f"model {name!r} returned shape {tuple(raw.shape)}, expected "
                            f"({batch}, {spec.max_horizon}, {n_targets})"
                        )
                    pred = invert_norm(raw.detach().to("cpu", torch.float64), stats, mean)
                    error = pred - target
                    accumulator = accumulators[name]
                    accumulator.sse.index_add_(0, keys, error.square())
                    accumulator.sae.index_add_(0, keys, error.abs())
                    accumulator.n_per_key.index_add_(
                        0, keys, torch.ones((batch,), dtype=torch.int64)
                    )
                offset += batch
    finally:
        for name, was_training in previous_modes.items():
            module = models[name]
            if isinstance(module, nn.Module) and was_training:
                module.train()

    if offset != len(dataset):
        raise RuntimeError(
            f"the loader yielded {offset} windows but the dataset holds {len(dataset)}"
        )
    for name, accumulator in accumulators.items():
        expected = torch.full((n_keys,), per_realization, dtype=torch.int64)
        if not torch.equal(accumulator.n_per_key, expected):
            raise RuntimeError(
                f"model {name!r} scored an uneven number of windows per realization (min "
                f"{int(accumulator.n_per_key.min())}, max {int(accumulator.n_per_key.max())}, "
                f"expected {per_realization})"
            )

    for name, accumulator in accumulators.items():
        if accumulator.sy is not target_sy or accumulator.syy is not target_syy:
            raise RuntimeError(f"model {name!r} does not share this pass's target sums")

    reference = accumulators[persistence_key]
    reference_sse, _ = reference.totals()
    sum_y, sum_yy = reference.target_totals()
    tables: list[pd.DataFrame] = []
    for name, accumulator in accumulators.items():
        sse, sae = accumulator.totals()
        table = metrics_table_from_sums(
            sse=sse,
            sae=sae,
            sse_persistence=reference_sse,
            sy=sum_y,
            syy=sum_yy,
            n=accumulator.n_windows,
            dof_names=dof_names,
            horizons=horizons,
            fs_hz=fs_hz,
        )
        lo, hi = bootstrap_skill_ci(
            accumulator.sse,
            reference.sse,
            horizons=horizons,
            n_boot=n_boot,
            ci_level=ci_level,
            seed=bootstrap_seed,
        )
        table.insert(0, "model", name)
        table["n_realizations"] = n_keys
        table["skill_ci_lo"] = _in_row_order(lo, len(dof_names), len(horizons))
        table["skill_ci_hi"] = _in_row_order(hi, len(dof_names), len(horizons))
        tables.append(table)

    combined = pd.concat(tables, ignore_index=True)
    own_skill = combined.loc[combined["model"] == persistence_key, "skill"].to_numpy()
    if not np.all(own_skill == 0.0):
        raise RuntimeError(
            f"the reference model {persistence_key!r} does not score exactly 0.0 against itself "
            f"(worst |skill| = {np.abs(own_skill).max():.3e})"
        )
    columns = ["model", *METRIC_COLUMNS, "n_realizations", "skill_ci_lo", "skill_ci_hi"]
    return combined[columns], accumulators


def _in_row_order(values: FloatArray, n_dofs: int, n_horizons: int) -> FloatArray:
    """Flatten a `(n_horizons, n_dofs)` array into the results table's row order."""
    if values.shape != (n_horizons, n_dofs):
        raise ValueError(f"expected shape ({n_horizons}, {n_dofs}), got {values.shape}")
    return np.asarray(values.T.reshape(-1), dtype=np.float64)


def _check_bootstrap_args(
    shapes: Sequence[tuple[int, ...]], *, horizons: tuple[int, ...], n_boot: int, ci_level: float
) -> None:
    """Validate the arguments every realization bootstrap in this module shares."""
    first = shapes[0]
    if any(shape != first for shape in shapes):
        raise ValueError(
            f"every SSE tensor must cover the same realizations and windows, got {list(shapes)}"
        )
    if len(first) != 3:
        raise ValueError(f"expected (n_keys, H, C_out), got {first}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if not 0.0 < ci_level < 1.0:
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    bad = [h for h in horizons if h < 1 or h > first[1]]
    if bad:
        raise ValueError(f"horizons {bad} are outside [1, {first[1]}]")


def _horizon_slice(sse: Tensor, horizons: tuple[int, ...]) -> FloatArray:
    """Select the reported horizons and flatten to `(n_keys, len(horizons) * C_out)`."""
    index = [h - 1 for h in horizons]
    n_keys = int(sse.shape[0])
    return np.asarray(sse[:, index, :].reshape(n_keys, -1).numpy(), dtype=np.float64)


def _bootstrap_counts(n_keys: int, n_boot: int, seed: int) -> FloatArray:
    """Draw multinomial resample counts over realizations."""
    rng = np.random.default_rng(seed)
    return np.asarray(
        rng.multinomial(n_keys, np.full(n_keys, 1.0 / n_keys), size=n_boot), dtype=np.float64
    )


def _percentile_interval(
    draws: FloatArray, *, ci_level: float, shape: tuple[int, int]
) -> tuple[FloatArray, FloatArray]:
    """Take a central percentile interval over the bootstrap axis."""
    tail = (1.0 - ci_level) / 2.0
    lo = np.quantile(draws, tail, axis=0).reshape(shape)
    hi = np.quantile(draws, 1.0 - tail, axis=0).reshape(shape)
    return np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)


def bootstrap_skill_ci(
    sse_model: Tensor,
    sse_persistence: Tensor,
    *,
    horizons: tuple[int, ...],
    n_boot: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> tuple[FloatArray, FloatArray]:
    """Bootstrap a skill confidence interval by resampling whole realizations."""
    _check_bootstrap_args(
        [tuple(sse_model.shape), tuple(sse_persistence.shape)],
        horizons=horizons,
        n_boot=n_boot,
        ci_level=ci_level,
    )
    n_keys = int(sse_model.shape[0])
    n_targets = int(sse_model.shape[2])
    model = _horizon_slice(sse_model, horizons)
    reference = _horizon_slice(sse_persistence, horizons)
    counts = _bootstrap_counts(n_keys, n_boot, seed)
    denominator = counts @ reference
    if np.any(denominator == 0.0):
        raise ValueError(
            "a bootstrap resample produced zero persistence SSE; the skill score is undefined there"
        )
    skill = 1.0 - (counts @ model) / denominator
    return _percentile_interval(skill, ci_level=ci_level, shape=(len(horizons), n_targets))


def paired_skill_difference_ci(
    sse_a: Tensor,
    sse_b: Tensor,
    sse_persistence: Tensor,
    *,
    horizons: tuple[int, ...],
    n_boot: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Bootstrap a paired interval for `skill(a) - skill(b)`."""
    _check_bootstrap_args(
        [tuple(sse_a.shape), tuple(sse_b.shape), tuple(sse_persistence.shape)],
        horizons=horizons,
        n_boot=n_boot,
        ci_level=ci_level,
    )
    n_keys = int(sse_a.shape[0])
    shape = (len(horizons), int(sse_a.shape[2]))
    a = _horizon_slice(sse_a, horizons)
    b = _horizon_slice(sse_b, horizons)
    reference = _horizon_slice(sse_persistence, horizons)
    total = reference.sum(axis=0)
    if np.any(total == 0.0):
        raise ValueError("persistence SSE is zero; the skill difference is undefined there")
    point = np.asarray(((b.sum(axis=0) - a.sum(axis=0)) / total).reshape(shape), dtype=np.float64)
    counts = _bootstrap_counts(n_keys, n_boot, seed)
    denominator = counts @ reference
    if np.any(denominator == 0.0):
        raise ValueError(
            "a bootstrap resample produced zero persistence SSE; the skill score is undefined there"
        )
    draws = (counts @ b - counts @ a) / denominator
    lo, hi = _percentile_interval(draws, ci_level=ci_level, shape=shape)
    return point, lo, hi


def per_cell_metrics(
    accumulators: Mapping[str, EvalAccumulator],
    dataset: DeckMotionDataset,
    *,
    persistence_key: str,
    horizons: tuple[int, ...],
    fs_hz: float,
    by: Sequence[str] = CELL_COLUMNS,
) -> pd.DataFrame:
    """Break the pooled results out by corpus grid cell."""
    if persistence_key not in accumulators:
        raise ValueError(f"persistence_key {persistence_key!r} is not among {sorted(accumulators)}")
    unknown = [axis for axis in by if axis not in _KEY_FIELD_INDEX]
    if unknown:
        raise ValueError(f"unknown cell axes {unknown}; known axes are {list(CELL_COLUMNS)}")
    keys = dataset.realization_keys
    for name, accumulator in accumulators.items():
        if accumulator.n_keys != len(keys):
            raise ValueError(
                f"accumulator {name!r} covers {accumulator.n_keys} realizations but the "
                f"dataset holds {len(keys)}"
            )
    dof_names = tuple(dataset.target_columns)
    groups: dict[tuple[str | float | int, ...], list[int]] = {}
    for position, key in enumerate(keys):
        cell = tuple(key[_KEY_FIELD_INDEX[axis]] for axis in by)
        groups.setdefault(cell, []).append(position)

    reference = accumulators[persistence_key]
    frames: list[pd.DataFrame] = []
    for cell_values, positions in sorted(groups.items(), key=repr):
        selector = torch.as_tensor(positions, dtype=torch.int64)
        reference_sse = reference.sse[selector].sum(dim=0).numpy().astype(np.float64)
        cell_sy = reference.sy[selector].sum(dim=0).numpy().astype(np.float64)
        cell_syy = reference.syy[selector].sum(dim=0).numpy().astype(np.float64)
        n = int(reference.n_per_key[selector].sum().item())
        for name, accumulator in accumulators.items():
            sse = accumulator.sse[selector].sum(dim=0).numpy().astype(np.float64)
            sae = accumulator.sae[selector].sum(dim=0).numpy().astype(np.float64)
            table = metrics_table_from_sums(
                sse=sse,
                sae=sae,
                sse_persistence=reference_sse,
                sy=cell_sy,
                syy=cell_syy,
                n=n,
                dof_names=dof_names,
                horizons=horizons,
                fs_hz=fs_hz,
            )
            table.insert(0, "model", name)
            for axis, value in zip(by, cell_values, strict=True):
                table[axis] = value
            table["n_realizations"] = len(positions)
            table["sse"] = _cell_sums(sse, dof_names, horizons)
            table["sae"] = _cell_sums(sae, dof_names, horizons)
            table["sse_persistence"] = _cell_sums(reference_sse, dof_names, horizons)
            table["sy"] = _cell_sums(cell_sy, dof_names, horizons)
            table["syy"] = _cell_sums(cell_syy, dof_names, horizons)
            frames.append(table)
    combined = pd.concat(frames, ignore_index=True)
    ordered = [
        "model",
        *by,
        "dof",
        "horizon_samples",
        "horizon_s",
        "n_realizations",
        "n_windows",
        "rmse",
        "mae",
        "rmse_persistence",
        "skill",
        "signal_std",
        "nrmse",
        "sse",
        "sae",
        "sse_persistence",
        "sy",
        "syy",
    ]
    return combined[ordered].sort_values(
        [*by, "model", "dof", "horizon_samples"], ignore_index=True
    )


def _cell_sums(
    values: FloatArray, dof_names: tuple[str, ...], horizons: tuple[int, ...]
) -> list[float]:
    """Flatten an `(H, C)` sum array into the metrics table's row order."""
    return [float(values[h - 1, c]) for c in range(len(dof_names)) for h in horizons]
