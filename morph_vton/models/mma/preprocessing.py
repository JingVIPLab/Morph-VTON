from __future__ import annotations

import math
from typing import NamedTuple, Tuple

import torch

from morph_vton.data.spatial_transforms import (
    SpatialTransformParams,
    apply_image_transform,
    apply_mask_transform,
)


class DepthNormalCondition(NamedTuple):
    depth: torch.Tensor
    normal: torch.Tensor
    normal_valid_mask: torch.Tensor


def _as_batched(tensor: torch.Tensor, channels: int, name: str) -> Tuple[torch.Tensor, bool]:
    squeeze = False
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
        squeeze = True
    if tensor.ndim != 4 or tensor.shape[1] != channels:
        raise ValueError(
            f"{name} must be [C,H,W] or [B,C,H,W] with C={channels}, "
            f"got shape={tuple(tensor.shape)}"
        )
    return tensor, squeeze


def _restore_batch(tensor: torch.Tensor, squeeze: bool) -> torch.Tensor:
    return tensor.squeeze(0) if squeeze else tensor


def normalize_normal_vectors(
    normal: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    normal_batched, squeeze = _as_batched(normal, channels=3, name="normal")
    if valid_mask is None:
        valid_mask_batched = torch.ones_like(normal_batched[:, :1])
    else:
        valid_mask_batched, mask_squeeze = _as_batched(
            valid_mask,
            channels=1,
            name="valid_mask",
        )
        if mask_squeeze != squeeze:
            raise ValueError("normal and valid_mask must use the same batch convention")
        if valid_mask_batched.shape[0] != normal_batched.shape[0] or valid_mask_batched.shape[-2:] != normal_batched.shape[-2:]:
            raise ValueError("normal and valid_mask batch/spatial shapes must match")

    magnitude = torch.linalg.vector_norm(normal_batched.float(), dim=1, keepdim=True)
    valid = (valid_mask_batched > 0.5) & (magnitude > eps)
    normalized = normal_batched.float() / magnitude.clamp_min(eps)
    normalized = torch.where(valid, normalized, torch.zeros_like(normalized))
    normalized = normalized.to(dtype=normal_batched.dtype)
    valid = valid.to(dtype=normal_batched.dtype)
    return _restore_batch(normalized, squeeze), _restore_batch(valid, squeeze)


def decode_normal_rgb(
    normal_rgb: torch.Tensor,
    valid_norm_threshold: float = 0.5,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    normal_rgb_batched, squeeze = _as_batched(
        normal_rgb,
        channels=3,
        name="normal_rgb",
    )
    decoded = normal_rgb_batched.float() * 2.0 - 1.0
    magnitude = torch.linalg.vector_norm(decoded, dim=1, keepdim=True)
    valid_mask = magnitude >= float(valid_norm_threshold)
    decoded = decoded / magnitude.clamp_min(eps)
    decoded = torch.where(valid_mask, decoded, torch.zeros_like(decoded))
    decoded = decoded.to(dtype=normal_rgb_batched.dtype)
    valid_mask = valid_mask.to(dtype=normal_rgb_batched.dtype)
    return _restore_batch(decoded, squeeze), _restore_batch(valid_mask, squeeze)


def transform_normal_vectors(
    normal: torch.Tensor,
    valid_mask: torch.Tensor,
    params: SpatialTransformParams,
) -> Tuple[torch.Tensor, torch.Tensor]:
    normal_batched, squeeze = _as_batched(normal, channels=3, name="normal")
    valid_mask_batched, mask_squeeze = _as_batched(
        valid_mask,
        channels=1,
        name="valid_mask",
    )
    if squeeze != mask_squeeze:
        raise ValueError("normal and valid_mask must use the same batch convention")
    if normal_batched.shape[0] != valid_mask_batched.shape[0] or normal_batched.shape[-2:] != valid_mask_batched.shape[-2:]:
        raise ValueError("normal and valid_mask batch/spatial shapes must match")

    transformed = apply_image_transform(normal_batched, params, mode="bilinear")
    transformed_mask = apply_mask_transform(valid_mask_batched, params)
    transformed = transformed.clone()

    if params.hflip:
        transformed[:, 0] = -transformed[:, 0]

    if abs(float(params.degrees)) > 1e-6:
        angle = math.radians(float(params.degrees))
        cosine = math.cos(angle)
        sine = math.sin(angle)
        normal_x = transformed[:, 0].clone()
        normal_y = transformed[:, 1].clone()
        transformed[:, 0] = cosine * normal_x - sine * normal_y
        transformed[:, 1] = sine * normal_x + cosine * normal_y

    transformed, transformed_mask = normalize_normal_vectors(
        transformed,
        valid_mask=transformed_mask,
    )
    return _restore_batch(transformed, squeeze), _restore_batch(transformed_mask, squeeze)


def transform_depth_map(
    depth: torch.Tensor,
    params: SpatialTransformParams,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    depth_batched, squeeze = _as_batched(depth, channels=1, name="depth")
    transformed = apply_image_transform(depth_batched, params, mode="bilinear")
    transformed = transformed.clamp(0.0, 1.0)
    if valid_mask is not None:
        valid_mask_batched, mask_squeeze = _as_batched(
            valid_mask,
            channels=1,
            name="valid_mask",
        )
        if squeeze != mask_squeeze:
            raise ValueError("depth and valid_mask must use the same batch convention")
        if transformed.shape != valid_mask_batched.shape:
            raise ValueError(
                f"transformed depth and valid_mask shapes must match, got {tuple(transformed.shape)} and {tuple(valid_mask_batched.shape)}"
            )
        transformed = transformed * valid_mask_batched.to(dtype=transformed.dtype)
    return _restore_batch(transformed, squeeze)


def prepare_depth_normal_condition(
    depth: torch.Tensor,
    normal_rgb: torch.Tensor,
    params: SpatialTransformParams,
    valid_norm_threshold: float = 0.5,
) -> DepthNormalCondition:
    decoded_normal, normal_valid_mask = decode_normal_rgb(
        normal_rgb,
        valid_norm_threshold=valid_norm_threshold,
    )
    transformed_normal, transformed_valid_mask = transform_normal_vectors(
        decoded_normal,
        normal_valid_mask,
        params,
    )
    transformed_depth = transform_depth_map(
        depth,
        params,
        valid_mask=transformed_valid_mask,
    )
    return DepthNormalCondition(
        depth=transformed_depth,
        normal=transformed_normal,
        normal_valid_mask=transformed_valid_mask,
    )
