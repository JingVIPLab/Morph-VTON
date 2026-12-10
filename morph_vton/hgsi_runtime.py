"""Shared v004 model loading and versioned adapter checkpoint contract."""
import json
import os
import random
from pathlib import Path

import torch
from omegaconf import OmegaConf
from diffusers import AutoencoderKL, DDPMScheduler
from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextModelWithProjection

from .models.unet import UNet2DConditionModel
from .models.cloth_encoder import ClothEncoder
from .models.hgsi_integration import attach_ssa_v004
from .pipelines.sdxl import MorphVTONPipeline

ROOT = Path(__file__).resolve().parents[1]
VERSION = "ssa_v004"
CONFIG_VERSION = "morph_vton_v1"


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_config(path):
    cfg = OmegaConf.to_container(OmegaConf.load(resolve_path(path)), resolve=True)
    if cfg["version"] not in (CONFIG_VERSION, VERSION):
        raise ValueError("Wrong version in configuration")
    if "hgsi" not in cfg:
        if "ssa" not in cfg:
            raise ValueError("HGSI architecture is missing from configuration")
        cfg["hgsi"] = cfg["ssa"]
    if cfg["model"]["precision"] not in ("fp16", "bf16"):
        raise ValueError("Only fp16/bf16 backbone is supported")
    return cfg


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def base_identity(cfg):
    result = {}
    for key in ("unet_checkpoint", "cloth_model", "inpaint_model", "vae_model"):
        path = resolve_path(cfg["model"][key]).resolve()
        stat = path.stat()
        result[key] = {"path": str(path), "size": stat.st_size if path.is_file() else None}
    return result


def load_models(cfg, training=False):
    if not torch.cuda.is_available():
        raise RuntimeError("The real SDXL runtime requires a CUDA device")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("v004 is a single-GPU implementation; do not launch with DDP")
    if os.environ.get("MIDUP_FUSION_BLOCK"):
        raise RuntimeError("Unset MIDUP_FUSION_BLOCK: v004 uses full reference fusion")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    dtype = torch.float16 if cfg["model"]["precision"] == "fp16" else torch.bfloat16
    paths = {key: str(resolve_path(cfg["model"][key])) for key in
             ("inpaint_model", "cloth_model", "vae_model", "unet_checkpoint")}
    common = {"local_files_only": True, "torch_dtype": dtype}
    unet = UNet2DConditionModel.from_pretrained(paths["inpaint_model"], subfolder="unet", **common)
    state = torch.load(paths["unet_checkpoint"], map_location="cpu", weights_only=True, mmap=True)
    unet.load_state_dict(state, strict=True)
    del state
    unet.add_clothing_text = False
    cloth = ClothEncoder.from_pretrained(paths["cloth_model"], subfolder="unet", variant="fp16", **common)
    vae = AutoencoderKL.from_pretrained(paths["vae_model"], **common)
    text1 = CLIPTextModel.from_pretrained(paths["inpaint_model"], subfolder="text_encoder", **common)
    text2 = CLIPTextModelWithProjection.from_pretrained(paths["inpaint_model"], subfolder="text_encoder_2", **common)
    token1 = CLIPTokenizer.from_pretrained(paths["inpaint_model"], subfolder="tokenizer", local_files_only=True)
    token2 = CLIPTokenizer.from_pretrained(paths["inpaint_model"], subfolder="tokenizer_2", local_files_only=True)
    scheduler = DDPMScheduler.from_pretrained(
        paths["inpaint_model"], subfolder="scheduler", local_files_only=True,
        rescale_betas_zero_snr=True, timestep_spacing="leading")
    for model in (unet, cloth, vae, text1, text2):
        model.requires_grad_(False).eval().to(device)
    pipeline = MorphVTONPipeline(vae=vae, text_encoder=text1, text_encoder_2=text2,
                            tokenizer=token1, tokenizer_2=token2, unet=unet,
                            scheduler=scheduler, add_watermarker=False)
    pipeline.to(device)
    # Attach after loading the strict original checkpoint and moving the backbone.
    ssa = attach_ssa_v004(unet, cfg["hgsi"]).to(device=device, dtype=torch.float32)
    ssa.requires_grad_(training)
    ssa.train(training)
    if training:
        unet.train()
        # Gradients through the frozen backbone are needed to train preceding adapters.
        if cfg["training"].get("gradient_checkpointing", True):
            unet.enable_gradient_checkpointing()
    pipeline.set_progress_bar_config(disable=True)
    return pipeline, cloth, ssa


def checkpoint_dir(run_name):
    if not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("run_name must be one directory name")
    return ROOT / "checkpoint" / VERSION / run_name


def save_checkpoint(path, ssa, cfg, step, optimizer=None, scaler=None, kind="training", training_state=None):
    path = Path(path).resolve()
    path.relative_to((ROOT / "checkpoint").resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {path}")
    payload = {"version": VERSION, "kind": kind, "step": step, "config": cfg,
               "base": base_identity(cfg), "layers": ssa.layer_names,
               "architecture": ssa.architecture,
               "ssa": {k: v.detach().cpu() for k, v in ssa.state_dict().items()},
               "optimizer": optimizer.state_dict() if optimizer else None,
               "scaler": scaler.state_dict() if scaler else None,
               "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
               "python_rng": random.getstate(), "training_state": training_state}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return str(path)


def load_checkpoint(path, ssa, cfg, optimizer=None, scaler=None, allow_relocated_base=False):
    payload = torch.load(resolve_path(path), map_location="cpu", weights_only=True)
    if payload["version"] != VERSION or payload["architecture"] != ssa.architecture or payload["layers"] != ssa.layer_names:
        raise ValueError("SSA checkpoint version/architecture/layer mapping mismatch")
    current_base = base_identity(cfg)
    if payload["base"] != current_base:
        same_unet_size = payload["base"]["unet_checkpoint"]["size"] == current_base["unet_checkpoint"]["size"]
        if not allow_relocated_base or not same_unet_size or optimizer is not None:
            raise ValueError("HGSI checkpoint base model paths/sizes differ; inference may use --allow_relocated_base only when the main U-Net checkpoint size matches")
        print("Warning: loading HGSI with relocated model paths; verify that model files match the original run", flush=True)
    ssa.load_state_dict(payload["ssa"], strict=True)
    if optimizer is not None:
        if payload["optimizer"] is None:
            raise ValueError("Checkpoint has no optimizer; cannot resume training")
        # The schedule may be extended when resuming. Model, optimization,
        # loss, and data settings must still match exactly.
        checkpoint_training = dict(payload["config"]["training"])
        current_training = dict(cfg["training"])
        for key in ("epochs", "save_every_steps", "resume_every_steps"):
            checkpoint_training.pop(key, None)
            current_training.pop(key, None)
        if checkpoint_training != current_training:
            raise ValueError("Resume requires the same training configuration")
        if payload["config"]["data"] != cfg["data"]:
            raise ValueError("Resume requires the same data configuration")
        optimizer.load_state_dict(payload["optimizer"])
        if scaler is not None:
            scaler.load_state_dict(payload["scaler"])
        torch.set_rng_state(payload["torch_rng"])
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
        random.setstate(payload["python_rng"])
    return payload


def load_training_checkpoint(path, unet, hgsi, mma, cfg, allow_relocated_base=False):
    payload = path if isinstance(path, dict) else torch.load(resolve_path(path), map_location="cpu", weights_only=True)
    if payload.get("format") != "morph_vton_v1":
        raise ValueError("Expected a Morph-VTON training checkpoint")
    if payload["architecture"] != hgsi.architecture or payload["layers"] != hgsi.layer_names:
        raise ValueError("HGSI architecture or layer mapping differs")
    current_base = base_identity(cfg)
    if payload["base"] != current_base:
        same_unet_size = payload["base"]["unet_checkpoint"]["size"] == current_base["unet_checkpoint"]["size"]
        if not allow_relocated_base or not same_unet_size:
            raise ValueError("Training checkpoint base differs; relocation requires matching main U-Net size")
    expected_attention = {
        name for name in unet.state_dict()
        if (".attn1." in name or ".attn2." in name) and not name.startswith("ssa_v004.")
    }
    if set(payload["unet_attention"]) != expected_attention:
        raise ValueError("Main U-Net attention keys do not match")
    with torch.no_grad():
        state = unet.state_dict()
        for name, value in payload["unet_attention"].items():
            state[name].copy_(value)
    mode = payload["mode"]
    if mode not in ("baseline", "mma", "hgsi", "full"):
        raise ValueError(f"Unknown training mode: {mode}")
    use_hgsi = mode in ("hgsi", "full")
    use_mma = mode in ("mma", "full")
    if use_hgsi:
        hgsi.load_state_dict(payload["hgsi"], strict=True)
    hgsi.enabled = use_hgsi
    if use_mma:
        if mma is None:
            raise ValueError("Checkpoint requires an MMA instance")
        mma.load_state_dict(payload["mma"], strict=True)
    return payload


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
