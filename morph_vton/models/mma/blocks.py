from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_count(channels: int, requested_groups: int) -> int:
    groups = min(channels, requested_groups)
    while channels % groups != 0:
        groups -= 1
    return groups


class DownsampleResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_groups: int = 32,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError(
                f"in_channels and out_channels must be positive, got {in_channels}, {out_channels}"
            )
        if norm_groups <= 0:
            raise ValueError(f"norm_groups must be positive, got {norm_groups}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm1 = nn.GroupNorm(
            group_count(in_channels, norm_groups),
            in_channels,
        )
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1,
        )
        self.norm2 = nn.GroupNorm(
            group_count(out_channels, norm_groups),
            out_channels,
        )
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.shortcut = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=2,
            padding=0,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 4:
            raise ValueError(
                f"hidden_states must be [B,C,H,W], got shape={tuple(hidden_states.shape)}"
            )
        if hidden_states.shape[1] != self.in_channels:
            raise ValueError(
                f"channel mismatch: expected {self.in_channels}, got {hidden_states.shape[1]}"
            )
        residual = self.shortcut(hidden_states)
        hidden_states = self.conv1(F.silu(self.norm1(hidden_states)))
        hidden_states = self.conv2(F.silu(self.norm2(hidden_states)))
        return hidden_states + residual
