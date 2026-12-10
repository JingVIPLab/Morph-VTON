"""Run the SMPL-to-depth/normal preprocessing chain."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{label} not found: {path}")


def run(script: Path, arguments: list[str]) -> None:
    command = [sys.executable, str(script), *arguments]
    print("Running:", " ".join(command), flush=True)
    environment = os.environ.copy()
    environment.setdefault("PYOPENGL_PLATFORM", "egl")
    subprocess.run(command, check=True, env=environment)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate and refine SMPL meshes, then export depth/normal maps.")
    parser.add_argument("--mode", choices=("all", "render", "export"), default="all")
    parser.add_argument("--image_dir", type=Path, help="Person images, required for --mode all")
    parser.add_argument("--keypoints_dir", type=Path, help="OpenPose JSON directory for refinement")
    parser.add_argument("--parsing_dir", type=Path, help="Human-parsing PNG directory for refinement")
    parser.add_argument("--smpl_model", type=Path, help="Licensed SMPL model file for refinement")
    parser.add_argument("--refined_npz_dir", type=Path, help="Existing refined NPZ directory for --mode render")
    parser.add_argument("--myvton_root", type=Path, required=True, help="External HMR2 tooling root")
    parser.add_argument("--work_dir", type=Path, required=True, help="Intermediate extraction/refinement/render directory")
    parser.add_argument("--output_dir", type=Path, required=True, help="Final output directory containing depth/ and normal/")
    parser.add_argument("--checkpoint", type=Path, help="Optional HMR2 checkpoint")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--box_mode", choices=("full", "center"), default="center")
    parser.add_argument("--focal_length", type=float, default=5000.0)
    parser.add_argument("--limit", type=int, default=0, help="Refinement limit; 0 means all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    tooling = args.myvton_root / "test_vton"
    render_dir = args.work_dir / "rendered"
    if args.mode == "all":
        for path, label in ((args.image_dir, "image_dir"), (args.keypoints_dir, "keypoints_dir"), (args.parsing_dir, "parsing_dir")):
            if path is None:
                parser.error(f"--{label} is required for --mode all")
            require_dir(path, label)
        if args.smpl_model is None:
            parser.error("--smpl_model is required for --mode all")
        require_file(args.smpl_model, "smpl_model")
        extract_script = tooling / "extract_smpl_full.py"
        refine_script = tooling / "refine_smpl_legmask.py"
        require_file(extract_script, "SMPL extraction script")
        require_file(refine_script, "SMPL refinement script")
        initial_dir = args.work_dir / "initial_smpl"
        refined_dir = args.work_dir / "refined_smpl"
        extraction_args = ["--img_folder", str(args.image_dir), "--out_dir", str(initial_dir), "--box_mode", args.box_mode, "--batch_size", str(args.batch_size)]
        if args.checkpoint:
            extraction_args += ["--checkpoint", str(args.checkpoint)]
        run(extract_script, extraction_args)
        refinement_args = ["--npz_dir", str(initial_dir), "--kp_dir", str(args.keypoints_dir), "--img_dir", str(args.image_dir), "--parsing_dir", str(args.parsing_dir), "--out_dir", str(refined_dir), "--smpl_model", str(args.smpl_model), "--focal_length", str(args.focal_length)]
        if args.limit:
            refinement_args += ["--limit", str(args.limit)]
        run(refine_script, refinement_args)
        npz_dir = refined_dir / "npz"
    else:
        npz_dir = args.refined_npz_dir

    if args.mode == "render" and npz_dir is None:
        parser.error("--refined_npz_dir is required for --mode render")
    if args.mode != "export":
        require_dir(npz_dir, "refined NPZ directory")
        if not any(npz_dir.glob("*.npz")):
            raise RuntimeError(f"No refined SMPL NPZ files in {npz_dir}")

    exporter = Path(__file__).with_name("generate_depth_normal.py")
    require_file(exporter, "depth/normal exporter")
    export_args = ["--npz_dir", str(npz_dir or args.work_dir / "refined_smpl" / "npz"), "--myvton_root", str(args.myvton_root), "--render_dir", str(render_dir), "--output_dir", str(args.output_dir)]
    if args.mode == "export":
        export_args.append("--export_only")
    if args.checkpoint:
        export_args += ["--checkpoint", str(args.checkpoint)]
    if args.overwrite:
        export_args.append("--overwrite")
    run(exporter, export_args)


if __name__ == "__main__":
    main()
