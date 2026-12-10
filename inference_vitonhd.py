"""VITON-HD inference with HGSI, optional MMA, and latent repaint."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from morph_vton.data.data_utils import get_validation_pairs
from morph_vton.data.inference_inputs import get_inference_inputs_v004
from morph_vton.repaint_v002 import repaint_kwargs_v002
from morph_vton.hgsi_runtime import (
    ROOT,
    load_checkpoint,
    load_training_checkpoint,
    load_models,
    read_config,
    resolve_path,
    seed_all,
    write_json,
)
from morph_vton.models.mma import DepthNormalMultiScaleAdapter
from morph_vton.models.mma.preprocessing import decode_normal_rgb
def coverage(mask):
    return float((np.asarray(mask.convert("L")) >= 128).mean())

def load_adapter_residuals(data_root, person_name, cfg, adapter, scale, height, width, device, dtype):
    folder = Path(data_root) / cfg["data"]["test_folder"]
    stem = Path(person_name).stem
    def physical_path(kind):
        for suffix in (Path(person_name).suffix, ".png", ".jpg", ".jpeg"):
            candidate = folder / kind / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"Missing {kind} map for {person_name} in {folder / kind}")
    depth = Image.open(physical_path("depth")).convert("L").resize((width, height), Image.Resampling.BILINEAR)
    normal = Image.open(physical_path("normal")).convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    depth_tensor = pil_to_tensor(depth).float().unsqueeze(0).to(device=device) / 255.0
    normal_rgb = pil_to_tensor(normal).float().unsqueeze(0).to(device=device) / 255.0
    normal_tensor, valid_mask = decode_normal_rgb(normal_rgb)
    with torch.no_grad():
        output = adapter(depth_tensor * valid_mask, normal_tensor, scale=float(scale))
    return tuple(value.to(dtype=dtype) for value in output)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/morph_vton_vitonhd.yaml")
    checkpoint_group = parser.add_mutually_exclusive_group(required=True)
    checkpoint_group.add_argument("--hgsi_checkpoint")
    checkpoint_group.add_argument("--checkpoint")
    parser.add_argument("--allow_relocated_base", action="store_true")
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--pair_type", choices=["paired", "unpaired", "both"], default="both")
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--allow_smoke_checkpoint", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--disable_repaint", action="store_true")
    # 新增参数：开启跳过已生成文件
    parser.add_argument("--skip_exist", action="store_true", help="skip already generated image and mask")
    parser.add_argument("--use_depth_normal_adapter", action="store_true")
    parser.add_argument("--depth_normal_adapter_checkpoint", default=None)
    parser.add_argument("--depth_normal_adapter_scale", type=float, default=1.0)
    args = parser.parse_args()

    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        raise ValueError("run_name must be one directory name")
    if args.num_samples < 1:
        raise ValueError("num_samples must be positive")
    cfg = read_config(args.config)
    settings = cfg["inference"]
    if args.steps is not None:
        settings["steps"] = args.steps
    if args.height is not None:
        settings["height"] = args.height
    if args.width is not None:
        settings["width"] = args.width
    if settings["steps"] < 2 or not 0 <= settings["intermediate_ratio"] < 1:
        raise ValueError("PMG requires steps >= 2 and 0 <= intermediate_ratio < 1")
    use_repaint = settings["use_repaint"] and not args.disable_repaint
    output = ROOT / "outputs" / "vitonhd" / args.run_name

    # ============ 修改点：保留保护逻辑，只有不开启skip的时候才检查空目录 ============
    if not args.skip_exist:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Use a new inference run name: {output}")

    seed_all(settings["seed"])
    pipe, cloth_encoder, ssa = load_models(cfg, training=False)
    depth_normal_adapter = None
    if args.checkpoint:
        if args.use_depth_normal_adapter or args.depth_normal_adapter_checkpoint:
            raise ValueError("--checkpoint contains MMA weights; do not pass legacy MMA flags")
        payload = torch.load(resolve_path(args.checkpoint), map_location="cpu", weights_only=True)
        if payload.get("mode") in ("mma", "full"):
            depth_normal_adapter = DepthNormalMultiScaleAdapter().to(pipe.unet.device, dtype=torch.float32).eval()
        payload = load_training_checkpoint(payload, pipe.unet, ssa, depth_normal_adapter, cfg, args.allow_relocated_base)
        checkpoint_kind = payload["mode"]
    else:
        if args.use_depth_normal_adapter:
            if args.depth_normal_adapter_checkpoint is None:
                raise ValueError("--depth_normal_adapter_checkpoint is required")
            depth_normal_adapter = DepthNormalMultiScaleAdapter().to(pipe.unet.device, dtype=torch.float32).eval()
            adapter_payload = torch.load(args.depth_normal_adapter_checkpoint, map_location="cpu", weights_only=False)
            depth_normal_adapter.load_state_dict(adapter_payload["model_state_dict"], strict=True)
        payload = load_checkpoint(args.hgsi_checkpoint, ssa, cfg, allow_relocated_base=args.allow_relocated_base)
        if payload["kind"] == "smoke_only" and not args.allow_smoke_checkpoint:
            raise ValueError("Diagnostic HGSI checkpoint requires --allow_smoke_checkpoint")
        checkpoint_kind = payload["kind"]
    # Model initialization must not consume the sampling RNG sequence.
    seed_all(settings["seed"])
    dtype = pipe.unet.dtype
    data_root = resolve_path(cfg["data"]["root"])
    records = []
    kinds = ["paired", "unpaired"] if args.pair_type == "both" else [args.pair_type]
    for kind in kinds:
        pairs = get_validation_pairs(
            data_root_dir=str(data_root), is_paired=kind == "paired", data_type="test",
            n_samples=args.num_samples, prompt_version="v12", text_file_postfix="gpt4o.json",
        )
        for person_name, cloth_name, full_prompt, cloth_prompt in zip(*pairs):
            stem_person = Path(person_name).stem
            stem_cloth = Path(cloth_name).stem
            folder = output / kind
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{stem_person}__{stem_cloth}.jpg"
            mask_path = folder / f"{path.stem}_mask.png"

            # ================== 新增跳过逻辑 ==================
            if args.skip_exist and path.exists() and mask_path.exists():
                print(f"[SKIP] existing: {stem_person}__{stem_cloth}", flush=True)
                # 读取mask信息用于record
                test_folder = data_root / cfg["data"]["test_folder"]
                fine_mask_path = test_folder / cfg["data"]["test_fine_mask_directory"] / f"{stem_person}_mask.png"
                if not fine_mask_path.is_file():
                    fine_mask_path = fine_mask_path.with_name(f"{stem_person}.png")
                coarse_folder = data_root / cfg["data"].get("test_coarse_folder", cfg["data"]["test_folder"])
                coarse_mask_path = coarse_folder / cfg["data"]["test_coarse_mask_directory"] / f"{stem_person}_mask.png"
                if not coarse_mask_path.is_file():
                    coarse_mask_path = coarse_mask_path.with_name(f"{stem_person}.png")
                fine_mask = Image.open(fine_mask_path)
                coarse_mask = Image.open(coarse_mask_path)
                # 构造记录
                record = {
                    "path": str(path), "person": person_name, "cloth": cloth_name,
                    "full_prompt": full_prompt, "cloth_prompt": cloth_prompt,
                    "fine_mask_path": str(fine_mask_path),
                    "coarse_mask_path": str(coarse_mask_path),
                    "mask_coverage": {
                        "fine": coverage(fine_mask), "coarse": coverage(coarse_mask),
                        "dynamic": coverage(Image.open(mask_path)), "final": coverage(Image.open(mask_path)),
                    },
                    "use_repaint": use_repaint,
                    "repaint_callback_calls": {
                        "pmg_prepass": 0,
                        "final_denoise": 0,
                    },
                }
                records.append(record)
                continue
            # ==================================================

            (
                person, fine_mask, coarse_mask, pose, cloth,
                fine_mask_path, coarse_mask_path,
            ) = get_inference_inputs_v004(
                data_root, cfg["data"], person_name, cloth_name,
                settings["height"], settings["width"],
            )
            common = dict(
                cloth_encoder=cloth_encoder, cloth_encoder_image=cloth,
                prompt=full_prompt, prompt_clothing=cloth_prompt,
                height=settings["height"], width=settings["width"],
                guidance_scale=settings["guidance_scale"],
                guidance_scale_img=settings["guidance_scale_img"],
                guidance_scale_text=settings["guidance_scale_text"],
                num_inference_steps=settings["steps"], use_jointcond=True,
                interm_cloth_start_ratio=settings["intermediate_ratio"], generator=None,
            )
            if depth_normal_adapter is not None and float(args.depth_normal_adapter_scale) != 0.0:
                common["depth_normal_adapter_residuals"] = load_adapter_residuals(
                    data_root, person_name, cfg, depth_normal_adapter,
                    args.depth_normal_adapter_scale, settings["height"], settings["width"],
                    pipe.unet.device, dtype,
                )
            prepass_kwargs, prepass_repaint = repaint_kwargs_v002(pipe, use_repaint)
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                dynamic = pipe.get_interm_clothmask(
                    image=person, mask_image=coarse_mask, pose_image=pose,
                    **common, **prepass_kwargs,
                )
                dynamic = dynamic.resize(
                    (settings["width"], settings["height"]), Image.Resampling.NEAREST)
                dynamic_array = np.asarray(dynamic.convert("L"))
                fine_array = np.asarray(fine_mask.convert("L"))
                final_mask = Image.fromarray(
                    np.maximum(fine_array, dynamic_array).astype(np.uint8)).convert("RGB")
                final_kwargs, final_repaint = repaint_kwargs_v002(pipe, use_repaint)
                image = pipe(
                    image=person, mask_image=final_mask, pose_image=pose,
                    **common, **final_kwargs,
                ).images[0]
            image.save(path)
            final_mask.save(folder / f"{path.stem}_mask.png")
            record = {
                "path": str(path), "person": person_name, "cloth": cloth_name,
                "full_prompt": full_prompt, "cloth_prompt": cloth_prompt,
                "fine_mask_path": str(fine_mask_path),
                "coarse_mask_path": str(coarse_mask_path),
                "mask_coverage": {
                    "fine": coverage(fine_mask), "coarse": coverage(coarse_mask),
                    "dynamic": coverage(dynamic), "final": coverage(final_mask),
                },
                "use_repaint": use_repaint,
                "repaint_callback_calls": {
                    "pmg_prepass": prepass_repaint.calls if prepass_repaint else 0,
                    "final_denoise": final_repaint.calls if final_repaint else 0,
                },
            }
            records.append(record)
            print(
                f"Saved {path} | fine={record['mask_coverage']['fine']:.2%} "
                f"coarse={record['mask_coverage']['coarse']:.2%} repaint={use_repaint}",
                flush=True,
            )
    if ssa.enabled and not all(value > 0 for value in ssa.calls.values()):
        raise RuntimeError("One or more configured HGSI layers were never executed")
    write_json(output / "inference_v004.json", {
        "version": "ssa_v004", "checkpoint": str(resolve_path(args.checkpoint or args.hgsi_checkpoint)),
        "checkpoint_kind": checkpoint_kind, "config": cfg,
        "effective_use_repaint": use_repaint, "outputs": records, "ssa_calls": ssa.calls,
    })
if __name__ == "__main__":
    main()
