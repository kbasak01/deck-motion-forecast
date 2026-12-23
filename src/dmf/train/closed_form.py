"""Closed-form fitting of the linear baselines from streaming sufficient statistics."""

import time
from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve

from dmf.data.dataset import DeckMotionDataset, make_dataloader
from dmf.data.normalize import normalize_target
from dmf.models.ar import ARForecaster, lag_features
from dmf.models.dlinear import series_decompose
from dmf.models.dlinear_ols import DLinearOLS
from dmf.models.heads import quantile_fan
from dmf.models.persistence import DampedPersistence, DecayFit, solve_decay_tau
from dmf.models.residual_interval import EmpiricalResidualInterval
from dmf.typedefs import FloatArray, IntArray

__all__ = [
    "RESIDUAL_QUANTILE_MAX_WINDOWS",
    "ARFitReport",
    "DecayFitReport",
    "DecayMoments",
    "DecompFitReport",
    "DecompMoments",
    "LagMoments",
    "ResidualIntervalFitReport",
    "TrainingMoments",
    "accumulate_training_moments",
    "fit_ar",
    "fit_damped_persistence",
    "fit_dlinear_ols",
    "fit_residual_interval",
    "solve_ar_coefficients",
    "solve_decomp_coefficients",
    "subset_columns",
]

# Windows the empirical residual quantiles are estimated from, at most.
RESIDUAL_QUANTILE_MAX_WINDOWS = 25_000

# Seed of the batch order and of the optional target permutation.
_SHUFFLE_SEED = 20260826


@dataclass(frozen=True)
class LagMoments:
    """Streaming sufficient statistics for the AR normal equations."""

    n: int
    sx: FloatArray
    sy: FloatArray
    syy: FloatArray
    gram: FloatArray
    cross: FloatArray
    max_order: int
    n_input_channels: int
    max_horizon: int
    n_target_channels: int


@dataclass(frozen=True)
class DecayMoments:
    """Streaming sufficient statistics for the damped-persistence decay constant."""

    n: int
    sxx: FloatArray
    sxy: FloatArray
    syy: FloatArray


@dataclass(frozen=True)
class DecompMoments:
    """Streaming sufficient statistics for the closed-form DLinear normal equations."""

    n_windows: int
    n_rows: int
    sx: FloatArray
    sy: FloatArray
    syy: FloatArray
    gram: FloatArray
    cross: FloatArray
    kernel_size: int
    lookback: int
    max_horizon: int
    n_target_channels: int


@dataclass(frozen=True)
class TrainingMoments:
    """Everything the closed-form fitters need, from one pass over the training split."""

    lag: LagMoments
    decay: DecayMoments
    fitted_on: str
    n_windows: int
    shuffled_targets: bool
    wall_time_s: float
    decomp: DecompMoments | None = None


@dataclass(frozen=True)
class ARFitReport:
    """Diagnostics from one AR solve."""

    order: int
    ridge: float
    cond_r: float
    n_fitted_parameters: int
    residual_train_mse: float
    fit_time_s: float


@dataclass(frozen=True)
class DecayFitReport:
    """Diagnostics from one damped-persistence fit."""

    fit: DecayFit
    n_fitted_parameters: int
    residual_train_mse: float
    fit_time_s: float


@dataclass(frozen=True)
class DecompFitReport:
    """Diagnostics from one closed-form DLinear solve."""

    kernel_size: int
    ridge: float
    cond_r: float
    n_fitted_parameters: int
    residual_train_mse: float
    fit_time_s: float


@dataclass(frozen=True)
class ResidualIntervalFitReport:
    """Diagnostics from one `EmpiricalResidualInterval` fit."""

    point: DecompFitReport
    fitted_on: str
    n_windows_total: int
    n_windows_used: int
    window_stride: int
    residual_val_mse: float
    n_fitted_parameters: int
    fit_time_s: float


def accumulate_training_moments(
    dataset: DeckMotionDataset,
    *,
    max_order: int,
    batch_size: int = 4096,
    num_workers: int = 4,
    shuffle_targets: bool = False,
    decompose_kernel: int | None = None,
) -> TrainingMoments:
    """Stream the AR, damped-persistence and DLinear sufficient statistics in one pass."""
    if dataset.partition != "train":
        raise ValueError(
            "moments must be accumulated on a training partition, got "
            f"{dataset.regime}/{dataset.partition}"
        )
    spec = dataset.window_spec
    if not 1 <= max_order <= spec.lookback:
        raise ValueError(f"max_order must be in [1, lookback={spec.lookback}], got {max_order}")
    if decompose_kernel is not None and not 1 <= decompose_kernel <= spec.lookback:
        raise ValueError(
            f"decompose_kernel must be in [1, lookback={spec.lookback}], got {decompose_kernel}"
        )

    stats = dataset.norm_stats.subset(dataset.target_columns)
    n_in = len(dataset.input_columns)
    n_out = len(dataset.target_columns)
    horizon = spec.max_horizon
    d_max = max_order * n_in
    n_outputs = horizon * n_out

    sx = torch.zeros(d_max, dtype=torch.float64)
    sy = torch.zeros(n_outputs, dtype=torch.float64)
    syy = torch.zeros(n_outputs, dtype=torch.float64)
    gram = torch.zeros(d_max, d_max, dtype=torch.float64)
    cross = torch.zeros(d_max, n_outputs, dtype=torch.float64)
    sxx = torch.zeros(n_out, dtype=torch.float64)
    sxy = torch.zeros(horizon, n_out, dtype=torch.float64)
    syy_decay = torch.zeros(n_out, dtype=torch.float64)
    d_decomp = 2 * spec.lookback
    sx_d = torch.zeros(d_decomp, dtype=torch.float64)
    sy_d = torch.zeros(horizon, dtype=torch.float64)
    syy_d = torch.zeros(horizon, dtype=torch.float64)
    gram_d = torch.zeros(d_decomp, d_decomp, dtype=torch.float64)
    cross_d = torch.zeros(d_decomp, horizon, dtype=torch.float64)
    count = 0

    generator = torch.Generator().manual_seed(_SHUFFLE_SEED)
    loader = make_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle_targets,
        num_workers=num_workers,
        seed=_SHUFFLE_SEED,
    )
    started = time.perf_counter()
    with torch.no_grad():
        for x, y, window_mean in loader:
            xd = x.double()
            yn = normalize_target(y.double(), stats, window_mean.double())
            if shuffle_targets:
                yn = yn[torch.randperm(yn.shape[0], generator=generator)]
            feats = lag_features(xd, max_order)
            targets = yn.reshape(yn.shape[0], -1)
            count += int(yn.shape[0])
            sx += feats.sum(dim=0)
            sy += targets.sum(dim=0)
            syy += torch.square(targets).sum(dim=0)
            gram += feats.T @ feats
            cross += feats.T @ targets
            last = xd[:, -1, :n_out]
            sxx += torch.square(last).sum(dim=0)
            sxy += torch.einsum("nc,nhc->hc", last, yn)
            syy_decay += torch.square(yn).sum(dim=(0, 1))
            if decompose_kernel is not None:
                # One row per (window, channel): DLinear shares one (L -> H) map across channels.
                trend, remainder = series_decompose(xd[:, :, :n_out], decompose_kernel)
                rows = int(yn.shape[0]) * n_out
                feats_d = torch.cat(
                    [
                        trend.transpose(1, 2).reshape(rows, spec.lookback),
                        remainder.transpose(1, 2).reshape(rows, spec.lookback),
                    ],
                    dim=1,
                )
                targets_d = yn.permute(0, 2, 1).reshape(rows, horizon)
                sx_d += feats_d.sum(dim=0)
                sy_d += targets_d.sum(dim=0)
                syy_d += torch.square(targets_d).sum(dim=0)
                gram_d += feats_d.T @ feats_d
                cross_d += feats_d.T @ targets_d
    elapsed = time.perf_counter() - started

    return TrainingMoments(
        lag=LagMoments(
            n=count,
            sx=sx.numpy(),
            sy=sy.numpy(),
            syy=syy.numpy(),
            gram=gram.numpy(),
            cross=cross.numpy(),
            max_order=max_order,
            n_input_channels=n_in,
            max_horizon=horizon,
            n_target_channels=n_out,
        ),
        decay=DecayMoments(n=count, sxx=sxx.numpy(), sxy=sxy.numpy(), syy=syy_decay.numpy()),
        fitted_on=f"{dataset.regime}/{dataset.partition}",
        n_windows=count,
        shuffled_targets=shuffle_targets,
        wall_time_s=elapsed,
        decomp=None
        if decompose_kernel is None
        else DecompMoments(
            n_windows=count,
            n_rows=count * n_out,
            sx=sx_d.numpy(),
            sy=sy_d.numpy(),
            syy=syy_d.numpy(),
            gram=gram_d.numpy(),
            cross=cross_d.numpy(),
            kernel_size=decompose_kernel,
            lookback=spec.lookback,
            max_horizon=horizon,
            n_target_channels=n_out,
        ),
    )


def subset_columns(*, order: int, n_input_channels: int, n_input_used: int) -> IntArray:
    """Return the design-matrix columns of a leading channel subset, in design order."""
    if not 1 <= n_input_used <= n_input_channels:
        raise ValueError(
            f"n_input_used must be in [1, n_input_channels={n_input_channels}], got {n_input_used}"
        )
    lags = np.arange(order, dtype=np.int64)[:, None] * n_input_channels
    channels = np.arange(n_input_used, dtype=np.int64)[None, :]
    return (lags + channels).reshape(-1)


def solve_ar_coefficients(
    moments: LagMoments, *, order: int, ridge: float, n_input_used: int | None = None
) -> tuple[FloatArray, FloatArray, float]:
    """Solve the centred, whitened normal equations for one AR order."""
    if not 1 <= order <= moments.max_order:
        raise ValueError(f"order must be in [1, {moments.max_order}], got {order}")
    if ridge < 0.0:
        raise ValueError(f"ridge must be non-negative, got {ridge}")
    if moments.n < 2:
        raise ValueError(f"need at least 2 windows to solve, got {moments.n}")

    cols = _design_columns(moments, order=order, n_input_used=n_input_used)
    return _solve_centred_whitened(
        n=float(moments.n),
        sx=moments.sx[cols],
        sy=moments.sy,
        gram=moments.gram[np.ix_(cols, cols)],
        cross=moments.cross[cols, :],
        ridge=ridge,
        labels=cols,
        feature_kind="lag features",
    )


def _solve_centred_whitened(
    *,
    n: float,
    sx: FloatArray,
    sy: FloatArray,
    gram: FloatArray,
    cross: FloatArray,
    ridge: float,
    labels: IntArray,
    feature_kind: str,
) -> tuple[FloatArray, FloatArray, float]:
    """Solve one centred, whitened, ridge-regularised least-squares system."""
    mx = sx / n
    my = sy / n
    gram_c = gram / n - np.outer(mx, mx)
    cross_c = cross / n - np.outer(mx, my)
    d = int(mx.size)

    scale = np.sqrt(np.diag(gram_c))
    dead = np.flatnonzero(scale <= 0.0)
    if dead.size:
        raise ValueError(
            f"{feature_kind} {labels[dead].tolist()} have zero variance on the training split"
        )
    corr = gram_c / np.outer(scale, scale)
    corr = 0.5 * (corr + corr.T)
    cond_r = float(np.linalg.cond(corr))

    rhs = cross_c / scale[:, None]
    regularised = corr + ridge * np.eye(d)
    try:
        z = cho_solve(cho_factor(regularised, lower=True, check_finite=False), rhs)
    except np.linalg.LinAlgError:
        z = np.linalg.lstsq(regularised, rhs, rcond=None)[0]
    weight = z / scale[:, None]
    bias = my - weight.T @ mx
    return weight, bias, cond_r


def solve_decomp_coefficients(
    moments: DecompMoments, *, ridge: float
) -> tuple[FloatArray, FloatArray, float]:
    """Solve the centred, whitened normal equations of the closed-form DLinear."""
    if ridge < 0.0:
        raise ValueError(f"ridge must be non-negative, got {ridge}")
    if moments.n_rows < 2:
        raise ValueError(f"need at least 2 regression rows to solve, got {moments.n_rows}")
    return _solve_centred_whitened(
        n=float(moments.n_rows),
        sx=moments.sx,
        sy=moments.sy,
        gram=moments.gram,
        cross=moments.cross,
        ridge=ridge,
        labels=np.arange(moments.sx.size, dtype=np.int64),
        feature_kind="decomposed design columns",
    )


def _design_columns(moments: LagMoments, *, order: int, n_input_used: int | None) -> IntArray:
    """Return the moment columns one AR fit reads, resolving the None default."""
    used = moments.n_input_channels if n_input_used is None else int(n_input_used)
    return subset_columns(order=order, n_input_channels=moments.n_input_channels, n_input_used=used)


def _ar_residual_mse(
    moments: LagMoments, weight: FloatArray, order: int, n_input_used: int | None = None
) -> float:
    """Return the training MSE of a solved AR model, from the moments alone."""
    cols = _design_columns(moments, order=order, n_input_used=n_input_used)
    return _residual_mse(
        n=float(moments.n),
        sx=moments.sx[cols],
        sy=moments.sy,
        syy=moments.syy,
        gram=moments.gram[np.ix_(cols, cols)],
        cross=moments.cross[cols, :],
        weight=weight,
    )


def _residual_mse(
    *,
    n: float,
    sx: FloatArray,
    sy: FloatArray,
    syy: FloatArray,
    gram: FloatArray,
    cross: FloatArray,
    weight: FloatArray,
) -> float:
    """Return the training MSE of a solved linear model, from its moments alone."""
    mx = sx / n
    my = sy / n
    gram_c = gram / n - np.outer(mx, mx)
    cross_c = cross / n - np.outer(mx, my)
    syy_c = syy / n - np.square(my)
    quad = np.einsum("dj,dk,kj->j", weight, gram_c, weight)
    return float(np.mean(syy_c - 2.0 * np.einsum("dj,dj->j", weight, cross_c) + quad))


def fit_ar(
    moments: TrainingMoments,
    *,
    order: int,
    ridge: float,
    lookback: int,
    n_input_channels: int,
    n_target_channels: int,
    n_input_used: int | None = None,
) -> tuple[ARForecaster, ARFitReport]:
    """Fit an `ARForecaster` from accumulated moments."""
    lag = moments.lag
    if lag.n_input_channels != n_input_channels or lag.n_target_channels != n_target_channels:
        raise ValueError(
            f"moments cover C_in={lag.n_input_channels}, C_out={lag.n_target_channels} but "
            f"the model wants C_in={n_input_channels}, C_out={n_target_channels}"
        )
    started = time.perf_counter()
    weight, bias, cond_r = solve_ar_coefficients(
        lag, order=order, ridge=ridge, n_input_used=n_input_used
    )
    residual = _ar_residual_mse(lag, weight, order, n_input_used)
    elapsed = time.perf_counter() - started

    model = ARForecaster(
        lookback=lookback,
        max_horizon=lag.max_horizon,
        n_input_channels=n_input_channels,
        n_target_channels=n_target_channels,
        order=order,
        ridge=ridge,
        n_input_used=n_input_used,
    )
    model.set_coefficients(weight, bias)
    model.eval()
    return model, ARFitReport(
        order=order,
        ridge=ridge,
        cond_r=cond_r,
        n_fitted_parameters=model.n_fitted_parameters,
        residual_train_mse=residual,
        fit_time_s=elapsed,
    )


def fit_damped_persistence(
    moments: TrainingMoments,
    *,
    fs_hz: float,
    lookback: int,
    n_input_channels: int,
    n_target_channels: int,
    channels: tuple[str, ...] | None = None,
) -> tuple[DampedPersistence, DecayFitReport]:
    """Fit a `DampedPersistence` from accumulated moments."""
    decay = moments.decay
    if decay.sxy.shape[1] != n_target_channels:
        raise ValueError(
            f"decay moments cover {decay.sxy.shape[1]} channels, model wants {n_target_channels}"
        )
    started = time.perf_counter()
    fit = solve_decay_tau(decay.sxx, decay.sxy, decay.syy, fs_hz, channels=channels)
    elapsed = time.perf_counter() - started

    model = DampedPersistence(
        lookback=lookback,
        max_horizon=decay.sxy.shape[0],
        n_input_channels=n_input_channels,
        n_target_channels=n_target_channels,
        tau_samples=fit.tau_samples,
    )
    model.eval()
    residual = float(np.sum(fit.sse) / (decay.n * decay.sxy.shape[0] * n_target_channels))
    return model, DecayFitReport(
        fit=fit,
        n_fitted_parameters=model.n_fitted_parameters,
        residual_train_mse=residual,
        fit_time_s=elapsed,
    )


def fit_dlinear_ols(
    moments: TrainingMoments,
    *,
    kernel_size: int,
    ridge: float,
    lookback: int,
    n_input_channels: int,
    n_target_channels: int,
) -> tuple[DLinearOLS, DecompFitReport]:
    """Fit a `DLinearOLS` from accumulated moments."""
    decomp = moments.decomp
    if decomp is None:
        raise ValueError("these moments carry no decomposed design")
    if decomp.kernel_size != kernel_size:
        raise ValueError(
            f"moments were accumulated at kernel_size={decomp.kernel_size} but the model wants "
            f"{kernel_size}"
        )
    if decomp.lookback != lookback or decomp.n_target_channels != n_target_channels:
        raise ValueError(
            f"moments cover L={decomp.lookback}, C_out={decomp.n_target_channels} but the "
            f"model wants L={lookback}, C_out={n_target_channels}"
        )
    started = time.perf_counter()
    weight, bias, cond_r = solve_decomp_coefficients(decomp, ridge=ridge)
    residual = _residual_mse(
        n=float(decomp.n_rows),
        sx=decomp.sx,
        sy=decomp.sy,
        syy=decomp.syy,
        gram=decomp.gram,
        cross=decomp.cross,
        weight=weight,
    )
    elapsed = time.perf_counter() - started

    model = DLinearOLS(
        lookback=lookback,
        max_horizon=decomp.max_horizon,
        n_input_channels=n_input_channels,
        n_target_channels=n_target_channels,
        kernel_size=kernel_size,
        ridge=ridge,
    )
    model.set_coefficients(weight, bias)
    model.eval()
    return model, DecompFitReport(
        kernel_size=kernel_size,
        ridge=ridge,
        cond_r=cond_r,
        n_fitted_parameters=model.n_fitted_parameters,
        residual_train_mse=residual,
        fit_time_s=elapsed,
    )


def fit_residual_interval(
    moments: TrainingMoments,
    val: DeckMotionDataset,
    *,
    kernel_size: int,
    ridge: float,
    lookback: int,
    n_input_channels: int,
    n_target_channels: int,
    n_quantiles: int = len(quantile_fan(9)),
    batch_size: int = 4096,
    num_workers: int = 0,
    max_windows: int = RESIDUAL_QUANTILE_MAX_WINDOWS,
) -> tuple[EmpiricalResidualInterval, ResidualIntervalFitReport]:
    """Fit the interval baseline: a closed-form point model plus its validation residuals."""
    if val.partition != "val":
        raise ValueError(
            "the empirical residual quantiles must be fitted on the validation partition, got "
            f"{val.regime}/{val.partition}"
        )
    if max_windows < 1:
        raise ValueError(f"max_windows must be positive, got {max_windows}")
    spec = val.window_spec
    if spec.lookback != lookback or len(val.target_columns) != n_target_channels:
        raise ValueError(
            f"the validation partition holds L={spec.lookback}, C_out="
            f"{len(val.target_columns)} but the model wants L={lookback}, "
            f"C_out={n_target_channels}"
        )

    started = time.perf_counter()
    point_model, point_report = fit_dlinear_ols(
        moments,
        kernel_size=kernel_size,
        ridge=ridge,
        lookback=lookback,
        n_input_channels=n_input_channels,
        n_target_channels=n_target_channels,
    )

    n_total = len(val)
    stride = max(1, -(-n_total // max_windows))
    stats = val.norm_stats.subset(val.target_columns)
    loader = make_dataloader(
        val, batch_size=batch_size, shuffle=False, num_workers=num_workers, seed=0
    )
    chunks: list[FloatArray] = []
    position = 0
    with torch.no_grad():
        for x, y, window_mean in loader:
            n = int(x.shape[0])
            # Keep every `stride`-th window of the whole partition.
            offset = (-position) % stride
            position += n
            if offset >= n:
                continue
            x_sub = x[offset::stride]
            y_sub = y[offset::stride]
            mean_sub = window_mean[offset::stride]
            residual = normalize_target(y_sub, stats, mean_sub) - point_model(x_sub)
            chunks.append(residual.numpy())
    residuals = np.concatenate(chunks, axis=0)

    levels = np.asarray(quantile_fan(n_quantiles), dtype=np.float64)
    # (Q, H, C) -> (H, C, Q).
    fan = np.quantile(residuals.astype(np.float64), levels, axis=0).transpose(1, 2, 0)

    model = EmpiricalResidualInterval(
        lookback=lookback,
        max_horizon=spec.max_horizon,
        n_input_channels=n_input_channels,
        n_target_channels=n_target_channels,
        kernel_size=kernel_size,
        ridge=ridge,
        n_quantiles=n_quantiles,
    )
    model.point_model.load_state_dict(point_model.state_dict())
    model.set_residual_quantiles(fan)
    model.eval()
    return model, ResidualIntervalFitReport(
        point=point_report,
        fitted_on=f"{val.regime}/{val.partition}",
        n_windows_total=n_total,
        n_windows_used=int(residuals.shape[0]),
        window_stride=stride,
        residual_val_mse=float(np.mean(np.square(residuals.astype(np.float64)))),
        n_fitted_parameters=model.n_fitted_parameters,
        fit_time_s=time.perf_counter() - started,
    )
