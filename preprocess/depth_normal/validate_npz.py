"""Check whether external SMPL NPZ files match the depth/normal renderer input."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


REQUIRED_FIELDS = ("pred_vertices", "pred_cam", "box_center", "box_size", "image_path")


def validate_file(path: Path) -> list[str]:
    problems = []
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = sorted(set(REQUIRED_FIELDS) - set(data.files))
            if missing:
                return [f"missing fields: {', '.join(missing)}"]
            vertices = np.asarray(data["pred_vertices"])
            camera = np.asarray(data["pred_cam"])
            box_center = np.asarray(data["box_center"])
            box_size = np.asarray(data["box_size"])
            image_path = np.asarray(data["image_path"])
            if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
                problems.append("pred_vertices must be finite [N, 3] coordinates")
            if camera.shape != (3,) or not np.isfinite(camera).all():
                problems.append("pred_cam must be finite [3]")
            if box_center.shape != (2,) or not np.isfinite(box_center).all():
                problems.append("box_center must be finite [2]")
            if box_size.shape != (1,) or not np.isfinite(box_size).all() or np.any(box_size <= 0):
                problems.append("box_size must be one positive finite value in a [1] array")
            if image_path.ndim != 0:
                problems.append("image_path must be a scalar string")
            else:
                source_image = Path(str(image_path.item()))
                if not source_image.is_file() or cv2.imread(str(source_image)) is None:
                    problems.append(f"image_path is not a readable image: {source_image}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        problems.append(f"cannot load NPZ: {error}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the NPZ fields required by the existing SMPL renderer.")
    parser.add_argument("--npz_dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 checks every NPZ")
    args = parser.parse_args()
    paths = sorted(args.npz_dir.glob("*.npz"))
    if args.limit > 0:
        paths = paths[: args.limit]
    if not paths:
        parser.error(f"No NPZ files found in {args.npz_dir}")
    failures = 0
    for path in paths:
        problems = validate_file(path)
        if problems:
            failures += 1
            print(f"INVALID {path.name}: {'; '.join(problems)}")
    print(f"Checked {len(paths)} NPZ files; {failures} invalid")
    if failures:
        raise SystemExit(1)
    print("Field/shape checks passed. Camera convention and mesh coordinate system still require visual verification.")


if __name__ == "__main__":
    main()
