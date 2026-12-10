"""Image-space RePaint post-processing for my-vton inference outputs.

White pixels in the mask retain the generated try-on image. Black pixels are
restored from the original person image, matching MorphVTONPipeline's inpainting
mask convention. This is an image-space post-process, not a replacement for
the latent RePaint callback used during denoising.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated_dir", type=Path, required=True)
    parser.add_argument("--person_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--mask_dir",
        type=Path,
        default=None,
        help="Defaults to generated_dir; expected name: <generated_stem>_mask.png.",
    )
    parser.add_argument(
        "--feather_radius",
        type=float,
        default=0.0,
        help="Optional Gaussian blur radius for mask boundaries. Default: exact replacement.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of generated images to process; useful for smoke tests.",
    )
    return parser.parse_args()


def person_path(person_dir: Path, generated_name: str) -> Path:
    person_stem = Path(generated_name).stem.split("__", maxsplit=1)[0]
    for suffix in (".jpg", ".png", ".jpeg", ".webp"):
        candidate = person_dir / f"{person_stem}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No source person image for {generated_name}; expected {person_stem}.jpg/png/jpeg/webp in {person_dir}"
    )


def repaint(generated: Image.Image, person: Image.Image, mask: Image.Image, feather_radius: float) -> Image.Image:
    generated = generated.convert("RGB")
    person = person.convert("RGB").resize(generated.size, Image.Resampling.BICUBIC)
    mask = mask.convert("L").resize(generated.size, Image.Resampling.NEAREST)
    if feather_radius > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather_radius))
    alpha = np.asarray(mask, dtype=np.float32)[..., None] / 255.0
    output = alpha * np.asarray(generated, dtype=np.float32) + (1.0 - alpha) * np.asarray(person, dtype=np.float32)
    return Image.fromarray(np.clip(np.rint(output), 0, 255).astype(np.uint8))


def main() -> None:
    args = parse_args()
    if args.feather_radius < 0:
        raise ValueError("--feather_radius must be non-negative")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive when provided")
    for directory in (args.generated_dir, args.person_dir):
        if not directory.is_dir():
            raise NotADirectoryError(directory)

    mask_dir = args.mask_dir or args.generated_dir
    if not mask_dir.is_dir():
        raise NotADirectoryError(mask_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    generated_files = sorted(
        path for path in args.generated_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and not path.stem.endswith("_mask")
    )
    if args.limit is not None:
        generated_files = generated_files[: args.limit]
    records = []
    for generated_path in generated_files:
        output_path = args.output_dir / generated_path.name
        mask_path = mask_dir / f"{generated_path.stem}_mask.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing generated-region mask: {mask_path}")
        if output_path.exists() and not args.overwrite:
            records.append({"output": str(output_path), "status": "skipped"})
            continue

        source_person_path = person_path(args.person_dir, generated_path.name)
        with Image.open(generated_path) as generated, Image.open(source_person_path) as person, Image.open(mask_path) as mask:
            result = repaint(generated, person, mask, args.feather_radius)
            result.save(output_path, quality=95)

        records.append(
            {
                "output": str(output_path),
                "generated": str(generated_path),
                "person": str(source_person_path),
                "mask": str(mask_path),
                "status": "written",
            }
        )
        print(f"[written] {output_path.name}")

    manifest = {
        "mask_convention": "white=generated_tryon, black=restored_original_person",
        "feather_radius": args.feather_radius,
        "records": records,
    }
    (args.output_dir / "postprocess_repaint_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Completed: {sum(item['status'] == 'written' for item in records)}/{len(records)} images written")


if __name__ == "__main__":
    main()
