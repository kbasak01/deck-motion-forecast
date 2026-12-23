"""Temporal convolutional network: WaveNet-style dilated causal convolutions."""

from collections.abc import Sequence
from typing import ClassVar

from torch import Tensor, nn
from torch.nn.utils.parametrizations import weight_norm

from dmf.models.base import BaseForecaster
from dmf.models.heads import HeadKind, clamp_log_variance
from dmf.train.registry import register_model

__all__ = ["TCN", "TemporalBlock", "receptive_field"]


def receptive_field(kernel_size: int, dilations: Sequence[int], convs_per_block: int = 2) -> int:
    """Compute the receptive field of a dilated causal convolution stack."""
    if kernel_size < 2:
        raise ValueError(f"kernel_size must be at least 2, got {kernel_size}")
    dilation_list = [int(d) for d in dilations]
    if any(d < 1 for d in dilation_list):
        raise ValueError(f"dilations must all be positive, got {dilation_list}")
    if convs_per_block < 1:
        raise ValueError(f"convs_per_block must be positive, got {convs_per_block}")
    return 1 + convs_per_block * (kernel_size - 1) * sum(dilation_list)


class TemporalBlock(nn.Module):
    """One residual block: two weight-normalised dilated causal convolutions."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ) -> None:
        """Configure the block."""
        super().__init__()
        # Samples of left padding, all of which are trimmed off the right of the output.
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = weight_norm(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                padding=self.pad,
                dilation=dilation,
            )
        )
        self.conv2 = weight_norm(
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size,
                padding=self.pad,
                dilation=dilation,
            )
        )
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )
        self.relu_out = nn.ReLU()

    def _causal(self, conv: nn.Module, x: Tensor) -> Tensor:
        """Convolve with symmetric-length output, then drop the samples that see ahead."""
        out: Tensor = conv(x)
        return out[:, :, : -self.pad] if self.pad > 0 else out

    def forward(self, x: Tensor) -> Tensor:
        """Apply the residual block."""
        out = self.drop1(self.relu1(self._causal(self.conv1, x)))
        out = self.drop2(self.relu2(self._causal(self.conv2, out)))
        residual = x if self.downsample is None else self.downsample(x)
        activated: Tensor = self.relu_out(out + residual)
        return activated


@register_model("tcn")
class TCN(BaseForecaster):
    """Dilated causal convolution stack with a direct multi-horizon head."""

    FIT_KIND = "sgd"
    SUPPORTED_HEADS: ClassVar[tuple[HeadKind, ...]] = ("point", "quantile", "gaussian")

    def __init__(
        self,
        lookback: int,
        max_horizon: int,
        n_input_channels: int,
        n_target_channels: int,
        n_filters: int = 64,
        kernel_size: int = 3,
        dilations: Sequence[int] = (1, 2, 4, 8, 16, 32),
        dropout: float = 0.1,
        n_quantiles: int = 0,
        head: HeadKind | None = None,
    ) -> None:
        """Configure the model and verify its receptive field."""
        super().__init__(
            lookback, max_horizon, n_input_channels, n_target_channels, n_quantiles, head
        )
        self.dilations: tuple[int, ...] = tuple(int(d) for d in dilations)
        self.kernel_size = kernel_size
        self.n_filters = n_filters
        self.receptive_field = receptive_field(kernel_size, self.dilations)
        if self.receptive_field < lookback:
            raise ValueError(
                f"receptive field {self.receptive_field} < lookback {lookback}: the stack "
                f"cannot see the start of its own window (kernel_size={kernel_size}, "
                f"dilations={list(self.dilations)})"
            )
        blocks: list[nn.Module] = []
        channels = n_input_channels
        for dilation in self.dilations:
            blocks.append(TemporalBlock(channels, n_filters, kernel_size, dilation, dropout))
            channels = n_filters
        self.blocks = nn.Sequential(*blocks)
        self._head_width = max_horizon * n_target_channels * self.n_output_params
        self.head = nn.Linear(n_filters, self._head_width)

    def _predict(self, x: Tensor) -> Tensor:
        """Encode the lookback with the dilated stack and project to the horizon."""
        features: Tensor = self.blocks(x.transpose(1, 2))
        out: Tensor = self.head(features[:, :, -1])
        # out: (B, H * C_out * K) -> (B, H, C_out[, K])
        if self.head_kind == "point":
            return out.view(x.shape[0], self.max_horizon, self.n_target_channels)
        fanned = out.view(
            x.shape[0], self.max_horizon, self.n_target_channels, self.n_output_params
        )
        return clamp_log_variance(fanned) if self.head_kind == "gaussian" else fanned
