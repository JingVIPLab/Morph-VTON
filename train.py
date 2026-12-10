"""Train baseline, MMA, HGSI, or the full Morph-VTON with diffusion loss only."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.transforms.functional import pil_to_tensor

from morph_vton.data.hgsi_dataset import PairedTrainingDatasetV004
from morph_vton.data.hgsi_multicategory_dataset import MultiCategoryPairedTrainingDatasetV004
from morph_vton.hgsi_runtime import base_identity, load_models, read_config, seed_all
from morph_vton.models.mma import DepthNormalMultiScaleAdapter
from morph_vton.models.mma.preprocessing import decode_normal_rgb
from morph_vton.models.mutual_self_attention import ReferenceAttentionControl


MODES = {
    "baseline": (False, False),
    "mma": (True, False),
    "hgsi": (False, True),
    "full": (True, True),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/morph_vton_vitonhd.yaml")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--data_root", type=Path)
    parser.add_argument("--mma_checkpoint", type=Path)
    parser.add_argument("--hgsi_checkpoint", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--mma_scale", type=float, default=0.5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--sample_limit", type=int)
    parser.add_argument("--max_steps", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    return parser.parse_args()


def trainable_parameters(unet, hgsi, mma, mode):
    use_mma, use_hgsi = MODES[mode]
    unet.requires_grad_(False)
    for name, parameter in unet.named_parameters():
        if name.startswith("ssa_v004."):
            continue
        if ".attn1." in name or ".attn2." in name:
            parameter.requires_grad_(True)
            parameter.data = parameter.data.float()
    hgsi.requires_grad_(use_hgsi)
    if mma is not None:
        mma.requires_grad_(use_mma)
    selected = [parameter for parameter in unet.parameters() if parameter.requires_grad]
    if mma is not None:
        selected.extend(parameter for parameter in mma.parameters() if parameter.requires_grad)
    if not selected:
        raise RuntimeError("No trainable parameters selected")
    return selected


def geometry_residuals(sample_name, category, cfg, height, width, mma, scale, device, dtype):
    folder = Path(cfg["data"]["root"]) / cfg["data"].get("train_folder", "train")
    if category:
        folder = Path(cfg["data"]["root"]) / category / cfg["data"].get("train_folder", "train")
    stem = Path(sample_name).stem
    def find_map(kind):
        for suffix in (".png", ".jpg", ".jpeg"):
            candidate = folder / kind / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"Missing {kind} map for {stem} in {folder}")
    with Image.open(find_map("depth")) as source:
        depth = source.convert("L").resize((width, height), Image.Resampling.BILINEAR)
    with Image.open(find_map("normal")) as source:
        normal = source.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    depth_tensor = pil_to_tensor(depth).float().unsqueeze(0).to(device) / 255.0
    normal_rgb = pil_to_tensor(normal).float().unsqueeze(0).to(device) / 255.0
    normal_tensor, valid_mask = decode_normal_rgb(normal_rgb)
    return tuple(value.to(dtype) for value in mma(depth_tensor * valid_mask, normal_tensor, scale=scale))


def main():
    args = parse_args()
    use_mma, use_hgsi = MODES[args.mode]
    cfg = read_config(args.config)
    if args.data_root is not None:
        cfg["data"]["root"] = str(args.data_root.resolve())
    training = cfg["training"]
    if args.seed is not None:
        training["seed"] = args.seed
    if args.height is not None:
        training["height"] = args.height
    if args.width is not None:
        training["width"] = args.width
    if args.gradient_checkpointing:
        training["gradient_checkpointing"] = True
    if args.sample_limit is not None and args.sample_limit < 1:
        raise ValueError("sample_limit must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("max_steps must be positive")
    seed_all(training["seed"])
    dataset_type = MultiCategoryPairedTrainingDatasetV004 if cfg["data"].get("categories") else PairedTrainingDatasetV004
    dataset = dataset_type(cfg, sample_limit=args.sample_limit)
    pipe, cloth_encoder, hgsi = load_models(cfg, training=True)
    device, dtype = pipe.unet.device, pipe.unet.dtype
    mma = DepthNormalMultiScaleAdapter().to(device=device, dtype=torch.float32) if use_mma else None
    if args.mma_checkpoint is not None:
        if mma is None:
            raise ValueError("MMA checkpoint requires --mode mma or full")
        payload = torch.load(args.mma_checkpoint, map_location="cpu", weights_only=False)
        mma.load_state_dict(payload.get("mma", payload.get("model_state_dict", payload)), strict=True)
    if args.hgsi_checkpoint is not None:
        if not use_hgsi:
            raise ValueError("HGSI checkpoint requires --mode hgsi or full")
        payload = torch.load(args.hgsi_checkpoint, map_location="cpu", weights_only=True)
        hgsi.load_state_dict(payload.get("hgsi", payload.get("ssa", payload.get("ssa_state_dict", payload))), strict=True)
    parameters = trainable_parameters(pipe.unet, hgsi, mma, args.mode)
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate or training["learning_rate"], weight_decay=training["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)
    writer = ReferenceAttentionControl(cloth_encoder, mode="write", do_classifier_free_guidance=False, is_train=False, use_jointcond=True, fusion_blocks="full")
    reader = ReferenceAttentionControl(pipe.unet, mode="read", do_classifier_free_guidance=False, is_train=False, use_jointcond=True, fusion_blocks="full")
    hgsi.set_transition(1.0, False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs or training["epochs"]
    for epoch in range(epochs):
        dataset.set_epoch(epoch)
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(training["seed"] + epoch)).tolist()
        for step, index in enumerate(order):
            sample = dataset[index]
            person = sample["person"].unsqueeze(0).to(device=device, dtype=dtype)
            cloth = sample["cloth"].unsqueeze(0).to(device=device, dtype=dtype)
            mask = sample["mask"].unsqueeze(0).to(device=device, dtype=dtype)
            height, width = person.shape[-2:]
            time_ids = torch.tensor([[height, width, 0, 0, height, width]], device=device, dtype=dtype)
            writer.clear()
            reader.clear()
            with torch.no_grad():
                def encode(image):
                    return pipe.vae.encode(image).latent_dist.sample() * pipe.vae.config.scaling_factor
                latents = encode(person)
                masked_latents = encode(person * (1 - mask))
                cloth_latents = encode(cloth)
                person_text, _, person_pooled, _ = pipe.encode_prompt(sample["full_prompt"], device=device, do_classifier_free_guidance=False)
                cloth_text, _, cloth_pooled, _ = pipe.encode_prompt(sample["cloth_prompt"], device=device, do_classifier_free_guidance=False)
                cloth_encoder(cloth_latents, torch.zeros(1, device=device, dtype=torch.long), encoder_hidden_states=cloth_text, added_cond_kwargs={"text_embeds": cloth_pooled, "time_ids": time_ids}, return_dict=False)
                reader.update(writer, dtype=dtype)
            mask_latents = F.interpolate(mask, size=latents.shape[-2:], mode="nearest")
            noise = torch.randn_like(latents)
            timestep = torch.randint(0, pipe.scheduler.config.num_train_timesteps, (1,), device=device)
            noisy = pipe.scheduler.add_noise(latents, noise, timestep)
            model_input = torch.cat([noisy, mask_latents, masked_latents], dim=1)
            residuals = geometry_residuals(sample["name"], sample.get("category", cfg["data"].get("category")), cfg, height, width, mma, args.mma_scale, device, dtype) if use_mma else None
            optimizer.zero_grad(set_to_none=True)
            context = nullcontext() if use_hgsi else hgsi.disabled()
            with context, torch.autocast("cuda", dtype=dtype):
                prediction = pipe.unet(model_input, timestep, encoder_hidden_states=person_text, added_cond_kwargs={"text_embeds": person_pooled, "time_ids": time_ids}, depth_normal_adapter_residuals=residuals, return_dict=False)[0]
            if pipe.scheduler.config.prediction_type == "epsilon":
                target = noise
            elif pipe.scheduler.config.prediction_type == "v_prediction":
                target = pipe.scheduler.get_velocity(latents, noise, timestep)
            else:
                raise ValueError("Only epsilon and v_prediction objectives are supported")
            loss = F.mse_loss(prediction.float(), target.float())
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite diffusion loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if training.get("max_grad_norm"):
                torch.nn.utils.clip_grad_norm_(parameters, training["max_grad_norm"])
            scaler.step(optimizer)
            scaler.update()
            writer.clear()
            reader.clear()
            print(json.dumps({"mode": args.mode, "epoch": epoch + 1, "step": step + 1, "diffusion_loss": float(loss.detach())}), flush=True)
            if args.max_steps is not None and step + 1 >= args.max_steps:
                break
        state = {
            "format": "morph_vton_v1",
            "mode": args.mode,
            "epoch": epoch + 1,
            "base": base_identity(cfg),
            "architecture": hgsi.architecture,
            "layers": hgsi.layer_names,
            "unet_attention": {
                name: value.detach().cpu()
                for name, value in pipe.unet.state_dict().items()
                if (".attn1." in name or ".attn2." in name) and not name.startswith("ssa_v004.")
            },
        }
        if use_hgsi:
            state["hgsi"] = {name: value.detach().cpu() for name, value in hgsi.state_dict().items()}
        if use_mma:
            state["mma"] = {name: value.detach().cpu() for name, value in mma.state_dict().items()}
        torch.save(state, args.output_dir / f"epoch_{epoch + 1:03d}.pt")


if __name__ == "__main__":
    main()
