"""Encoder-only transformer with patch embedding."""

from typing import ClassVar

import torch
from torch import Tensor, nn

from dmf.models.base import BaseForecaster
from dmf.models.heads import HeadKind, clamp_log_variance
from dmf.train.registry import register_model

__all__ = ["PatchEmbedding", "TransformerForecaster"]


class PatchEmbedding(nn.Module):
    """Cut a lookback window into non-overlapping patches and linearly embed them."""

    def __init__(self, patch_len: int, n_input_channels: int, d_model: int) -> None:
        """Configure the embedding."""
        super().__init__()
        self.patch_len = patch_len
        self.n_input_channels = n_input_channels
        self.d_model = d_model
        self.projection = nn.Linear(patch_len * n_input_channels, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Embed a batch of windows into a token sequence."""
        lookback = int(x.shape[1])
        if lookback % self.patch_len != 0:
            raise ValueError(
                f"lookback ({lookback}) must be a multiple of patch_len ({self.patch_len})"
            )
        n_tokens = lookback // self.patch_len
        patches = x.reshape(x.shape[0], n_tokens, self.patch_len * self.n_input_channels)
        embedded: Tensor = self.projection(patches)
        return embedded


@register_model("transformer")
class TransformerForecaster(BaseForecaster):
    """Encoder-only transformer with learned positional encoding."""

    FIT_KIND = "sgd"
    SUPPORTED_HEADS: ClassVar[tuple[HeadKind, ...]] = ("point", "quantile", "gaussian")

    def __init__(
        self,
        lookback: int,
        max_horizon: int,
        n_input_channels: int,
        n_target_channels: int,
        patch_len: int = 10,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff: int = 256,
        dropout: float = 0.1,
        n_quantiles: int = 0,
        head: HeadKind | None = None,
    ) -> None:
        """Configure the model."""
        super().__init__(
            lookback, max_horizon, n_input_channels, n_target_channels, n_quantiles, head
        )
        if patch_len < 1:
            raise ValueError(f"patch_len must be positive, got {patch_len}")
        if lookback % patch_len != 0:
            raise ValueError(f"lookback ({lookback}) must be a multiple of patch_len ({patch_len})")
        if n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.patch_len = patch_len
        self.d_model = d_model
        self.n_tokens = lookback // patch_len
        self.patch_embed = PatchEmbedding(patch_len, n_input_channels, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(self.n_tokens, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.embed_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self._head_width = max_horizon * n_target_channels * self.n_output_params
        self.head = nn.Linear(self.n_tokens * d_model, self._head_width)

    def _predict(self, x: Tensor) -> Tensor:
        """Embed, attend over patches, and project to the horizon."""
        tokens: Tensor = self.embed_dropout(self.patch_embed(x) + self.pos_embed)
        encoded: Tensor = self.encoder(tokens)
        out: Tensor = self.head(encoded.reshape(x.shape[0], self.n_tokens * self.d_model))
        # out: (B, H * C_out * K) -> (B, H, C_out[, K])
        if self.head_kind == "point":
            return out.view(x.shape[0], self.max_horizon, self.n_target_channels)
        fanned = out.view(
            x.shape[0], self.max_horizon, self.n_target_channels, self.n_output_params
        )
        return clamp_log_variance(fanned) if self.head_kind == "gaussian" else fanned
