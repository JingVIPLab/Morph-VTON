from __future__ import annotations

import math
from typing import NamedTuple, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .attention import SpatialSelfAttention2D
from .blocks import DownsampleResidualBlock, group_count


class DepthNormalAdapterOutput(NamedTuple):
    residual_h8: torch.Tensor
    residual_h16: torch.Tensor
    residual_h32: torch.Tensor

    def as_unet_kwargs(self) -> dict:
        return {"depth_normal_adapter_residuals": tuple(self)}


class PhysicalConditionEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        stem_channels: int,
        stage_channels: Tuple[int, int, int],
        attention_heads: Tuple[int, int, int],
        window_size: int,
        norm_groups: int,
        attention_residual_scale_init: float,
    ) -> None:
        super().__init__()
        channels_h8, channels_h16, channels_h32 = stage_channels
        self.gradient_checkpointing = False
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                stem_channels,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.GroupNorm(
                group_count(stem_channels, norm_groups),
                stem_channels,
            ),
            nn.SiLU(),
        )
        self.to_h4 = DownsampleResidualBlock(
            stem_channels,
            channels_h8,
            norm_groups=norm_groups,
        )
        self.to_h8 = DownsampleResidualBlock(
            channels_h8,
            channels_h8,
            norm_groups=norm_groups,
        )
        self.attention_h8 = SpatialSelfAttention2D(
            channels=channels_h8,
            num_heads=attention_heads[0],
            mode="window",
            window_size=window_size,
            residual_scale_init=attention_residual_scale_init,
        )
        self.to_h16 = DownsampleResidualBlock(
            channels_h8,
            channels_h16,
            norm_groups=norm_groups,
        )
        self.attention_h16 = SpatialSelfAttention2D(
            channels=channels_h16,
            num_heads=attention_heads[1],
            mode="window",
            window_size=window_size,
            residual_scale_init=attention_residual_scale_init,
        )
        self.to_h32 = DownsampleResidualBlock(
            channels_h16,
            channels_h32,
            norm_groups=norm_groups,
        )
        self.attention_h32 = SpatialSelfAttention2D(
            channels=channels_h32,
            num_heads=attention_heads[2],
            mode="global",
            window_size=window_size,
            residual_scale_init=attention_residual_scale_init,
        )

    def _run(self, module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            return checkpoint(module, hidden_states, use_reentrant=False)
        return module(hidden_states)

    def forward(
        self,
        condition: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = self._run(self.stem, condition)
        hidden_states = self._run(self.to_h4, hidden_states)
        feature_h8 = self._run(self.to_h8, hidden_states)
        feature_h8 = self._run(self.attention_h8, feature_h8)
        feature_h16 = self._run(self.to_h16, feature_h8)
        feature_h16 = self._run(self.attention_h16, feature_h16)
        feature_h32 = self._run(self.to_h32, feature_h16)
        feature_h32 = self._run(self.attention_h32, feature_h32)
        return feature_h8, feature_h16, feature_h32

    def enable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = False


class ProjectedSumFusion(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depth_projection = nn.Conv2d(channels, channels, kernel_size=1)
        self.normal_projection = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(
        self,
        depth_feature: torch.Tensor,
        normal_feature: torch.Tensor,
    ) -> torch.Tensor:
        if depth_feature.shape != normal_feature.shape:
            raise ValueError(
                "depth and normal feature shapes must match, got "
                f"{tuple(depth_feature.shape)} and {tuple(normal_feature.shape)}"
            )
        return self.depth_projection(depth_feature) + self.normal_projection(normal_feature)


class DepthNormalMultiScaleAdapter(nn.Module):
    def __init__(
        self,
        stage_channels: Tuple[int, int, int] = (64, 128, 256),
        unet_channels: Tuple[int, int, int] = (320, 640, 1280),
        stem_channels: int = 32,
        attention_heads: Tuple[int, int, int] = (4, 8, 8),
        window_size: int = 8,
        norm_groups: int = 32,
        attention_residual_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        if len(stage_channels) != 3 or len(unet_channels) != 3:
            raise ValueError("stage_channels and unet_channels must each contain three values")
        if len(attention_heads) != 3:
            raise ValueError("attention_heads must contain three values")
        if any(channel <= 0 for channel in stage_channels + unet_channels):
            raise ValueError("all stage and U-Net channels must be positive")
        if stem_channels <= 0:
            raise ValueError(f"stem_channels must be positive, got {stem_channels}")

        self.stage_channels = tuple(stage_channels)
        self.unet_channels = tuple(unet_channels)
        encoder_kwargs = {
            "stem_channels": stem_channels,
            "stage_channels": self.stage_channels,
            "attention_heads": tuple(attention_heads),
            "window_size": window_size,
            "norm_groups": norm_groups,
            "attention_residual_scale_init": attention_residual_scale_init,
        }
        self.depth_encoder = PhysicalConditionEncoder(
            in_channels=1,
            **encoder_kwargs,
        )
        self.normal_encoder = PhysicalConditionEncoder(
            in_channels=3,
            **encoder_kwargs,
        )
        self.fusions = nn.ModuleList(
            [ProjectedSumFusion(channels) for channels in self.stage_channels]
        )
        self.zero_convs = nn.ModuleList(
            [
                nn.Conv2d(stage_channel, unet_channel, kernel_size=1)
                for stage_channel, unet_channel in zip(
                    self.stage_channels,
                    self.unet_channels,
                )
            ]
        )
        for zero_conv in self.zero_convs:
            nn.init.zeros_(zero_conv.weight)
            if zero_conv.bias is not None:
                nn.init.zeros_(zero_conv.bias)

    @staticmethod
    def _normalize_scales(scale: float | Sequence[float]) -> Tuple[float, float, float]:
        if isinstance(scale, (int, float)):
            scales = (float(scale),) * 3
        else:
            scales = tuple(float(value) for value in scale)
            if len(scales) != 3:
                raise ValueError(f"scale must be a scalar or three values, got {scales}")
        if not all(math.isfinite(value) for value in scales):
            raise ValueError(f"scale values must be finite, got {scales}")
        return scales

    def _validate_inputs(
        self,
        depth: torch.Tensor,
        normal: torch.Tensor,
    ) -> Tuple[int, int, int]:
        if depth.ndim != 4 or depth.shape[1] != 1:
            raise ValueError(f"depth must be [B,1,H,W], got shape={tuple(depth.shape)}")
        if normal.ndim != 4 or normal.shape[1] != 3:
            raise ValueError(f"normal must be [B,3,H,W], got shape={tuple(normal.shape)}")
        if depth.shape[0] != normal.shape[0] or depth.shape[-2:] != normal.shape[-2:]:
            raise ValueError(
                f"depth and normal batch/spatial shapes must match, got {tuple(depth.shape)} and {tuple(normal.shape)}"
            )
        if depth.device != normal.device or depth.dtype != normal.dtype:
            raise ValueError("depth and normal must use the same device and dtype")
        height, width = depth.shape[-2:]
        if height % 32 != 0 or width % 32 != 0:
            raise ValueError(
                f"depth and normal height/width must be divisible by 32, got {(height, width)}"
            )
        return depth.shape[0], height, width

    def _zero_output(
        self,
        depth: torch.Tensor,
        batch_size: int,
        height: int,
        width: int,
    ) -> DepthNormalAdapterOutput:
        return DepthNormalAdapterOutput(
            depth.new_zeros(batch_size, self.unet_channels[0], height // 8, width // 8),
            depth.new_zeros(batch_size, self.unet_channels[1], height // 16, width // 16),
            depth.new_zeros(batch_size, self.unet_channels[2], height // 32, width // 32),
        )

    def enable_gradient_checkpointing(self) -> None:
        self.depth_encoder.enable_gradient_checkpointing()
        self.normal_encoder.enable_gradient_checkpointing()

    def disable_gradient_checkpointing(self) -> None:
        self.depth_encoder.disable_gradient_checkpointing()
        self.normal_encoder.disable_gradient_checkpointing()

    def forward(
        self,
        depth: torch.Tensor,
        normal: torch.Tensor,
        scale: float | Sequence[float] = 1.0,
    ) -> DepthNormalAdapterOutput:
        batch_size, height, width = self._validate_inputs(depth, normal)
        scales = self._normalize_scales(scale)
        if scales == (0.0, 0.0, 0.0):
            return self._zero_output(depth, batch_size, height, width)

        depth_features = self.depth_encoder(depth)
        normal_features = self.normal_encoder(normal)
        residuals = []
        for depth_feature, normal_feature, fusion, zero_conv, residual_scale in zip(
            depth_features,
            normal_features,
            self.fusions,
            self.zero_convs,
            scales,
        ):
            fused_feature = fusion(depth_feature, normal_feature)
            residual = zero_conv(fused_feature)
            if residual_scale == 0.0:
                residual = torch.zeros_like(residual)
            else:
                residual = residual * residual_scale
            residuals.append(residual)

        return DepthNormalAdapterOutput(*residuals)
