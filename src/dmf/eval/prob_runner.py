"""Score probabilistic forecasts on identical windows, streaming per-realization sums."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from dmf.data.dataset import DeckMotionDataset, make_dataloader
from dmf.eval.probabilistic import (
    PROBABILISTIC_METRIC_COLUMNS,
    coverage_terms,
    crossing_terms,
    crps_terms,
    pinball_terms,
    probabilistic_table_from_sums,
    width_terms,
    winkler_terms,
)
from dmf.eval.runner import (
    _bootstrap_counts,
    _check_bootstrap_args,
    _check_norm_provenance,
    _in_row_order,
    _key_index,
    _percentile_interval,
)
from dmf.models.base import BaseForecaster
from dmf.models.heads import QUANTILE_FAN_9, PredictiveDistribution
from dmf.typedefs import FloatArray

__all__ = [
    "PROBABILISTIC_TABLE_COLUMNS",
    "ProbAccumulator",
    "bootstrap_picp_ci",
    "evaluate_probabilistic_models",
]

PROBABILISTIC_TABLE_COLUMNS: tuple[str, ...] = (
    ("model", "head", "n_realizations")
    + PROBABILISTIC_METRIC_COLUMNS
    + ("picp_ci_lo", "picp_ci_hi")
)

# The levels every head is scored at, whatever it was trained on.
SCORING_LEVELS: tuple[float, ...] = QUANTILE_FAN_9

# Nominal miscoverage.
DEFAULT_ALPHA: float = 0.1


@dataclass(frozen=True)
class ProbAccumulator:
    """Per-realization sums of the probabilistic scoring terms."""

    n_covered: Tensor
    width_sum: Tensor
    winkler_sum: Tensor
    crps_sum: Tensor
    pinball_sum: Tensor
    crossing_count: Tensor
    n_per_key: Tensor
    quantiles: tuple[float, ...]
    alpha: float

    @property
    def n_windows(self) -> int:
        """Total windows scored, summed over realizations."""
        return int(self.n_per_key.sum())

    @property
    def n_keys(self) -> int:
        """Number of realizations."""
        return int(self.n_per_key.shape[0])


def _empty_prob_accumulator(
    n_keys: int, max_horizon: int, n_targets: int, n_levels: int, *, alpha: float
) -> ProbAccumulator:
    """Allocate zeroed float64 sums for one model."""
    shape = (n_keys, max_horizon, n_targets)
    return ProbAccumulator(
        n_covered=torch.zeros(shape, dtype=torch.float64),
        width_sum=torch.zeros(shape, dtype=torch.float64),
        winkler_sum=torch.zeros(shape, dtype=torch.float64),
        crps_sum=torch.zeros(shape, dtype=torch.float64),
        pinball_sum=torch.zeros((*shape, n_levels), dtype=torch.float64),
        crossing_count=torch.zeros(shape, dtype=torch.float64),
        n_per_key=torch.zeros((n_keys,), dtype=torch.int64),
        quantiles=SCORING_LEVELS,
        alpha=alpha,
    )


def bootstrap_picp_ci(
    n_covered: Tensor,
    n_per_key: Tensor,
    *,
    horizons: tuple[int, ...],
    n_boot: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> tuple[FloatArray, FloatArray]:
    """Bootstrap a confidence interval for PICP by resampling whole realizations."""
    _check_bootstrap_args(
        [tuple(int(d) for d in n_covered.shape)],
        horizons=horizons,
        n_boot=n_boot,
        ci_level=ci_level,
    )
    index = [h - 1 for h in horizons]
    n_keys = int(n_covered.shape[0])
    n_targets = int(n_covered.shape[2])
    covered = np.asarray(n_covered[:, index, :].reshape(n_keys, -1).numpy(), dtype=np.float64)
    per_key = np.asarray(n_per_key.numpy(), dtype=np.float64)
    counts = _bootstrap_counts(n_keys, n_boot, seed)
    numerator = counts @ covered
    denominator = (counts @ per_key)[:, None]
    draws = np.asarray(numerator / denominator, dtype=np.float64)
    return _percentile_interval(draws, ci_level=ci_level, shape=(len(horizons), n_targets))


def evaluate_probabilistic_models(
    models: Mapping[str, BaseForecaster],
    dataset: DeckMotionDataset,
    *,
    horizons: tuple[int, ...],
    fs_hz: float,
    alpha: float = DEFAULT_ALPHA,
    batch_size: int = 4096,
    num_workers: int = 4,
    device: str = "cpu",
    n_boot: int = 1000,
    ci_level: float = 0.95,
    bootstrap_seed: int = 0,
    expected_keys: Sequence[object] | None = None,
) -> tuple[pd.DataFrame, dict[str, ProbAccumulator]]:
    """Score every probabilistic model on identical windows in one pass."""
    if not models:
        raise ValueError("models is empty; there is nothing to evaluate")
    point_models = sorted(n for n, m in models.items() if m.head_kind == "point")
    if point_models:
        raise ValueError(f"models {point_models} carry head_kind='point'")
    _check_norm_provenance(dataset)

    spec = dataset.window_spec
    dof_names = tuple(dataset.target_columns)
    n_targets = len(dof_names)
    keys = list(dataset.realization_keys)
    n_keys = len(keys)
    per_realization = dataset.windows_per_realization
    if n_keys * per_realization != len(dataset):
        raise RuntimeError(
            f"dataset reports {len(dataset)} windows but {n_keys} realizations x {per_realization} "
            f"windows each is {n_keys * per_realization}"
        )
    if expected_keys is not None and list(expected_keys) != keys:
        raise ValueError(
            "the realization keys of the probabilistic pass do not match the point pass's"
        )

    n_levels = len(SCORING_LEVELS)
    stats = dataset.norm_stats.subset(dof_names)
    scale = torch.as_tensor(stats.scale, dtype=torch.float64).reshape(1, 1, n_targets)
    accumulators = {
        name: _empty_prob_accumulator(n_keys, spec.max_horizon, n_targets, n_levels, alpha=alpha)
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
                key_index = _key_index(offset, batch, per_realization)
                target = y.double()
                mean = window_mean.double()
                inputs = x.to(torch_device)
                target_np = np.asarray(target.numpy(), dtype=np.float64)
                for name, model in models.items():
                    accumulator = accumulators[name]
                    raw = model.forward(inputs).detach().to("cpu", torch.float64)
                    expected = (batch, spec.max_horizon, n_targets, model.n_output_params)
                    if tuple(raw.shape) != expected:
                        raise ValueError(
                            f"model {name!r} returned shape {tuple(raw.shape)}, expected {expected}"
                        )
                    # Read the crossing rate off the RAW fan, before the distribution sorts it.
                    if model.head_kind == "quantile":
                        crossing = crossing_terms(np.asarray(raw.numpy(), dtype=np.float64))
                        accumulator.crossing_count.index_add_(
                            0, key_index, torch.as_tensor(crossing, dtype=torch.float64)
                        )
                    distribution = PredictiveDistribution(
                        raw, model.head_kind, model.quantile_levels
                    ).affine(scale, mean)
                    fan = np.asarray(
                        distribution.quantiles_at(SCORING_LEVELS).numpy(), dtype=np.float64
                    )
                    lower_t, upper_t = distribution.interval(alpha)
                    lower = np.asarray(lower_t.numpy(), dtype=np.float64)
                    upper = np.asarray(upper_t.numpy(), dtype=np.float64)

                    accumulator.n_covered.index_add_(
                        0,
                        key_index,
                        torch.as_tensor(
                            coverage_terms(lower, upper, target_np), dtype=torch.float64
                        ),
                    )
                    accumulator.width_sum.index_add_(
                        0,
                        key_index,
                        torch.as_tensor(width_terms(lower, upper), dtype=torch.float64),
                    )
                    accumulator.winkler_sum.index_add_(
                        0,
                        key_index,
                        torch.as_tensor(
                            winkler_terms(lower, upper, target_np, alpha),
                            dtype=torch.float64,
                        ),
                    )
                    accumulator.crps_sum.index_add_(
                        0,
                        key_index,
                        torch.as_tensor(
                            crps_terms(fan, target_np, SCORING_LEVELS), dtype=torch.float64
                        ),
                    )
                    accumulator.pinball_sum.index_add_(
                        0,
                        key_index,
                        torch.as_tensor(
                            pinball_terms(fan, target_np, SCORING_LEVELS),
                            dtype=torch.float64,
                        ),
                    )
                    accumulator.n_per_key.index_add_(
                        0, key_index, torch.ones((batch,), dtype=torch.int64)
                    )
                offset += batch
    finally:
        for name, was_training in previous_modes.items():
            module = models[name]
            if isinstance(module, nn.Module):
                module.train(was_training)

    frames: list[pd.DataFrame] = []
    for name, accumulator in accumulators.items():
        _check_crps_pinball_consistency(name, accumulator)
        table = probabilistic_table_from_sums(
            n_covered=np.asarray(accumulator.n_covered.numpy(), dtype=np.float64),
            width_sum=np.asarray(accumulator.width_sum.numpy(), dtype=np.float64),
            winkler_sum=np.asarray(accumulator.winkler_sum.numpy(), dtype=np.float64),
            crps_sum=np.asarray(accumulator.crps_sum.numpy(), dtype=np.float64),
            pinball_sum=np.asarray(accumulator.pinball_sum.numpy(), dtype=np.float64),
            crossing_count=np.asarray(accumulator.crossing_count.numpy(), dtype=np.float64),
            n=accumulator.n_windows,
            dof_names=dof_names,
            horizons=horizons,
            fs_hz=fs_hz,
            alpha=alpha,
        )
        lo, hi = bootstrap_picp_ci(
            accumulator.n_covered,
            accumulator.n_per_key,
            horizons=horizons,
            n_boot=n_boot,
            ci_level=ci_level,
            seed=bootstrap_seed,
        )
        table.insert(0, "model", name)
        table.insert(1, "head", models[name].head_kind)
        table.insert(2, "n_realizations", n_keys)
        table["picp_ci_lo"] = _in_row_order(lo, n_targets, len(horizons))
        table["picp_ci_hi"] = _in_row_order(hi, n_targets, len(horizons))
        frames.append(table)

    return pd.concat(frames, ignore_index=True)[list(PROBABILISTIC_TABLE_COLUMNS)], accumulators


def _check_crps_pinball_consistency(name: str, accumulator: ProbAccumulator) -> None:
    """Assert the CRPS and pinball sums describe the same fan."""
    derived = 2.0 * accumulator.pinball_sum.mean(dim=-1)
    if not torch.allclose(derived, accumulator.crps_sum, rtol=1e-9, atol=1e-9):
        worst = float((derived - accumulator.crps_sum).abs().max())
        raise RuntimeError(
            f"model {name!r}: crps_sum and pinball_sum disagree by up to {worst:.3e}"
        )
