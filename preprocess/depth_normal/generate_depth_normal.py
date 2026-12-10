"""Prepare depth and normal maps from refined SMPL meshes."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def export_maps(render_dir: Path, output_dir: Path, overwrite: bool) -> tuple[int, int]:
    normals = sorted((render_dir / "normal").glob("*.png"))
    if not normals:
        raise RuntimeError(f"No normal maps found in {render_dir / 'normal'}")
    depth_dir = output_dir / "depth"
    normal_dir = output_dir / "normal"
    depth_dir.mkdir(parents=True, exist_ok=True)
    normal_dir.mkdir(parents=True, exist_ok=True)
    exported = 0
    missing_depth = 0
    for normal_path in normals:
        stem = normal_path.stem.removesuffix("_normal")
        image_stem = re.sub(r"_person\d+$", "", stem)
        depth_npy = render_dir / "depth_npy" / f"{stem}_depth.npy"
        depth_png = render_dir / "depth_vis" / f"{stem}_depth_vis.png"
        if depth_npy.exists():
            depth = np.load(depth_npy).astype(np.float32)
            valid = np.isfinite(depth) & (depth > 1e-8)
            if not valid.any():
                missing_depth += 1
                continue
            near, far = np.percentile(depth[valid], [2, 98])
            depth = np.clip((depth - near) / (far - near + 1e-8), 0, 1)
            depth[~valid] = 0
            depth_image = np.rint(depth * 255).astype(np.uint8)
        elif depth_png.exists():
            depth_image = cv2.imread(str(depth_png), cv2.IMREAD_GRAYSCALE)
        else:
            depth_image = None
        normal_image = cv2.imread(str(normal_path), cv2.IMREAD_COLOR)
        if depth_image is None or normal_image is None or depth_image.shape != normal_image.shape[:2]:
            missing_depth += 1
            continue
        depth_out = depth_dir / f"{image_stem}.png"
        normal_out = normal_dir / f"{image_stem}.png"
        if not overwrite and (depth_out.exists() or normal_out.exists()):
            continue
        if not cv2.imwrite(str(depth_out), depth_image) or not cv2.imwrite(str(normal_out), normal_image):
            raise RuntimeError(f"Failed to write maps for {image_stem}")
        exported += 1
    return exported, missing_depth


def main() -> None:
    parser = argparse.ArgumentParser(description="Render refined SMPL NPZ to depth/normal PNGs without curvature.")
    parser.add_argument("--npz_dir", type=Path, required=True, help="Directory containing refined SMPL NPZ files")
    parser.add_argument("--output_dir", type=Path, required=True, help="Destination containing depth/ and normal/")
    parser.add_argument("--myvton_root", type=Path, required=True, help="HMR2/SMPL rendering project root")
    parser.add_argument("--render_dir", type=Path, required=True, help="Intermediate renderer output directory")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--export_only", action="store_true", help="Export already-rendered maps without GPU rendering")
    args = parser.parse_args()

    if not args.export_only:
        render_script = args.myvton_root / "test_vton" / "render_body_maps_full.py"
        if not render_script.is_file():
            parser.error(f"Renderer not found: {render_script}")
        if not args.npz_dir.is_dir() or not any(args.npz_dir.glob("*.npz")):
            parser.error(f"No refined NPZ files in {args.npz_dir}")
        command = [sys.executable, str(render_script), "--npz_dir", str(args.npz_dir), "--out_dir", str(args.render_dir)]
        if args.checkpoint:
            command.extend(["--checkpoint", str(args.checkpoint)])
        if args.overwrite:
            command.append("--overwrite")
        environment = os.environ.copy()
        environment.setdefault("PYOPENGL_PLATFORM", "egl")
        subprocess.run(command, check=True, env=environment)

    exported, missing_depth = export_maps(args.render_dir, args.output_dir, args.overwrite)
    print(f"Exported {exported} depth/normal pairs; skipped {missing_depth} incomplete pairs")
    if missing_depth:
        raise RuntimeError("Some normal maps had no valid matching depth map")


if __name__ == "__main__":
    main()
