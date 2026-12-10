from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialSelfAttention2D(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        mode: Literal["window", "global"],
        window_size: int = 8,
        residual_scale_init: float = 1e-3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if num_heads <= 0 or channels % num_heads != 0:
            raise ValueError(
                f"channels must be divisible by num_heads, got channels={channels}, heads={num_heads}"
            )
        if mode not in {"window", "global"}:
            raise ValueError(f"mode must be 'window' or 'global', got {mode!r}")
        if window_size <= 0:
            raise ValueError(f"window_size must be positive, got {window_size}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.mode = mode
        self.window_size = window_size
        self.dropout = dropout

        self.norm = nn.LayerNorm(channels)
        self.to_qkv = nn.Linear(channels, channels * 3, bias=True)
        self.to_out = nn.Linear(channels, channels, bias=True)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))

    def _attention(self, sequence: torch.Tensor) -> torch.Tensor:
        batch_size, token_count, channels = sequence.shape
        normalized = self.norm(sequence)
        qkv = self.to_qkv(normalized)
        qkv = qkv.reshape(
            batch_size,
            token_count,
            3,
            self.num_heads,
            self.head_dim,
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, token_count, channels)
        return self.to_out(attended)

    def _global_attention(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = hidden_states.shape
        sequence = hidden_states.flatten(2).transpose(1, 2)
        attended = self._attention(sequence)
        return attended.transpose(1, 2).reshape(batch_size, channels, height, width)

    def _window_attention(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = hidden_states.shape
        window_size = self.window_size
        pad_height = (window_size - height % window_size) % window_size
        pad_width = (window_size - width % window_size) % window_size
        padded = F.pad(hidden_states, (0, pad_width, 0, pad_height))
        padded_height, padded_width = padded.shape[-2:]
        height_windows = padded_height // window_size
        width_windows = padded_width // window_size

        windows = padded.permute(0, 2, 3, 1).reshape(
            batch_size,
            height_windows,
            window_size,
            width_windows,
            window_size,
            channels,
        )
        windows = windows.permute(0, 1, 3, 2, 4, 5).reshape(
            batch_size * height_windows * width_windows,
            window_size * window_size,
            channels,
        )
        attended = self._attention(windows)
        attended = attended.reshape(
            batch_size,
            height_windows,
            width_windows,
            window_size,
            window_size,
            channels,
        )
        attended = attended.permute(0, 1, 3, 2, 4, 5).reshape(
            batch_size,
            padded_height,
            padded_width,
            channels,
        )
        attended = attended[:, :height, :width].permute(0, 3, 1, 2).contiguous()
        return attended

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 4:
            raise ValueError(
                f"hidden_states must be [B,C,H,W], got shape={tuple(hidden_states.shape)}"
            )
        if hidden_states.shape[1] != self.channels:
            raise ValueError(
                f"channel mismatch: expected {self.channels}, got {hidden_states.shape[1]}"
            )
        if self.mode == "window":
            attended = self._window_attention(hidden_states)
        else:
            attended = self._global_attention(hidden_states)
        return hidden_states + self.residual_scale.to(dtype=hidden_states.dtype) * attended
