"""v002 latent repaint for the 9-channel MorphVTONPipeline inpaint pipeline."""
from typing import Dict

import torch
import torch.nn.functional as F


REPAINT_CALLBACK_INPUTS_V002 = (
    "latents",
    "mask",
    "noise",
    "image_latents",
    "timesteps",
)


def enable_repaint_v002(pipeline) -> None:
    """Expose tensors already present in sdxl.py to a v002 step-end callback."""
    channels = int(pipeline.unet.config.in_channels)
    if channels not in (9, 13):
        raise ValueError(f"use_repaint v002 expects a 9/13-channel inpaint UNet, got {channels}")
    allowed = list(pipeline._callback_tensor_inputs)
    for name in REPAINT_CALLBACK_INPUTS_V002:
        if name not in allowed:
            allowed.append(name)
    # Instance-local: v001 and the base pipeline remain unchanged.
    pipeline._callback_tensor_inputs = allowed


class LatentRepaintV002:
    """Keep the known region on its matching noise level after every denoise step."""

    def __init__(self):
        self.calls = 0

    def __call__(self, pipeline, step_index: int, timestep, tensors: Dict[str, torch.Tensor]):
        missing = [name for name in REPAINT_CALLBACK_INPUTS_V002 if name not in tensors]
        if missing:
            raise KeyError(f"Missing repaint callback tensors: {missing}")
        latents = tensors["latents"]
        mask = tensors["mask"]
        noise = tensors["noise"]
        image_latents = tensors["image_latents"]
        timesteps = tensors["timesteps"]

        batch = latents.shape[0]
        if image_latents.shape[0] != batch or noise.shape[0] != batch:
            raise ValueError("Repaint person latents/noise must match the denoising batch")
        if mask.shape[0] < batch:
            raise ValueError("Repaint mask batch is smaller than the denoising batch")
        # Joint CFG repeats mask as [uncond, image, image+text]; latent state is not repeated.
        known_mask = mask[:batch]
        if known_mask.shape[-2:] != latents.shape[-2:]:
            known_mask = F.interpolate(known_mask, size=latents.shape[-2:], mode="nearest")
        known_mask = known_mask.to(device=latents.device, dtype=latents.dtype).clamp_(0, 1)

        known_latents = image_latents.to(device=latents.device, dtype=latents.dtype)
        if step_index < len(timesteps) - 1:
            next_timestep = torch.as_tensor(timesteps[step_index + 1], device=latents.device)
            next_timestep = next_timestep.reshape(1).expand(batch)
            known_latents = pipeline.scheduler.add_noise(
                known_latents,
                noise.to(device=latents.device, dtype=latents.dtype),
                next_timestep,
            )

        self.calls += 1
        # White mask is generated; black mask is restored from the original person.
        repainted = known_mask * latents + (1.0 - known_mask) * known_latents
        return {"latents": repainted}


def repaint_kwargs_v002(pipeline, enabled: bool):
    if not enabled:
        return {}, None
    enable_repaint_v002(pipeline)
    callback = LatentRepaintV002()
    return {
        "callback_on_step_end": callback,
        "callback_on_step_end_tensor_inputs": list(REPAINT_CALLBACK_INPUTS_V002),
    }, callback
