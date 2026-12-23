"""Loss functions for point, quantile, and Gaussian heads."""

from collections.abc import Callable

import torch
from torch import Tensor

from dmf.models.heads import HeadKind

__all__ = [
    "LossFn",
    "gaussian_nll_loss",
    "mse_loss",
    "pinball_loss",
    "resolve_loss",
]

# A training objective: `(pred, target) -> scalar`.
LossFn = Callable[[Tensor, Tensor], Tensor]


def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Compute mean squared error."""
    if pred.shape != target.shape:
        raise ValueError(
            f"pred {tuple(pred.shape)} and target {tuple(target.shape)} must have the same shape"
        )
    return torch.mean(torch.square(pred - target))


def pinball_loss(pred: Tensor, target: Tensor, quantiles: tuple[float, ...]) -> Tensor:
    """Compute the pinball (quantile) loss over a quantile fan."""
    if pred.ndim != 4:
        raise ValueError(f"pred must have shape (B, H, C, Q), got {tuple(pred.shape)}")
    if tuple(pred.shape[:3]) != tuple(target.shape):
        raise ValueError(
            f"pred {tuple(pred.shape)} and target {tuple(target.shape)} disagree on (B, H, C)"
        )
    if len(quantiles) != int(pred.shape[-1]):
        raise ValueError(
            f"{len(quantiles)} quantile levels against a fan of width {int(pred.shape[-1])}"
        )
    levels = torch.as_tensor(quantiles, dtype=pred.dtype, device=pred.device)
    error = target.unsqueeze(-1) - pred
    return torch.mean(torch.maximum(levels * error, (levels - 1.0) * error))


def gaussian_nll_loss(mean: Tensor, log_var: Tensor, target: Tensor) -> Tensor:
    """Compute the Gaussian negative log-likelihood."""
    if mean.shape != log_var.shape or mean.shape != target.shape:
        raise ValueError(
            f"mean {tuple(mean.shape)}, log_var {tuple(log_var.shape)} and target "
            f"{tuple(target.shape)} must have the same shape"
        )
    return torch.mean(0.5 * (log_var + torch.square(target - mean) * torch.exp(-log_var)))


def resolve_loss(head: HeadKind, quantiles: tuple[float, ...] = ()) -> LossFn:
    """Return the training objective for a head kind."""
    if head == "point":
        if quantiles:
            raise ValueError(f"a point head carries no quantile levels, got {list(quantiles)}")
        return mse_loss
    if head == "quantile":
        if len(quantiles) < 2:
            raise ValueError(f"a quantile head needs at least 2 levels, got {list(quantiles)}")
        levels = tuple(quantiles)

        def _pinball(pred: Tensor, target: Tensor) -> Tensor:
            """Pinball loss at the configured fan."""
            return pinball_loss(pred, target, levels)

        return _pinball
    if head == "gaussian":
        if quantiles:
            raise ValueError(f"a gaussian head carries no quantile levels, got {list(quantiles)}")

        def _nll(pred: Tensor, target: Tensor) -> Tensor:
            """Gaussian NLL over a `(B, H, C, 2)` mean/log-variance output."""
            if pred.ndim != 4 or int(pred.shape[-1]) != 2:
                raise ValueError(f"a gaussian head must emit (B, H, C, 2), got {tuple(pred.shape)}")
            return gaussian_nll_loss(pred[..., 0], pred[..., 1], target)

        return _nll
    raise ValueError(f"unknown head kind {head!r}; expected point, quantile or gaussian")
