#!/usr/bin/env python3
"""Generate MorphVTONPipeline-style DressCode annotations with local Qwen2.5-VL.

Each sample is annotated from its person-wearing image and matched flat-lay
garment image.  Results are written as a mapping from DressCode sample ID to
the ``person`` and ``clothing`` dictionaries consumed by MorphVTONPipeline.
The JSONL sidecar is an append-only, resumable checkpoint.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


FIELDS = {
    "upper_body": {
        "person": [
            "body shape", "fit of upper cloth", "gender", "hair length",
            "sleeve rolling style", "pose", "hand pose", "tucking style",
        ],
        "clothing": [
            "upper cloth category", "material", "neckline", "sleeve", "upper cloth length",
        ],
    },
    "lower_body": {
        "person": [
            "body shape", "fit of lower cloth", "length of lower cloth", "gender",
            "pants rolling style", "pose", "hand pose", "tucking style",
        ],
        "clothing": ["lower cloth category", "material", "lower cloth length"],
    },
    "dresses": {
        "person": [
            "body shape", "fit of dresses", "length of dresses", "gender", "hair length",
            "pose", "hand pose",
        ],
        "clothing": ["dresses category", "material", "neckline", "dress length", "sleeve"],
    },
}


def pair_file(split_root: Path, split: str) -> Path:
    name = "train_pairs.txt" if split == "train" else "test_pairs_paired.txt"
    path = split_root / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def find_image(folder: Path, name: str) -> Path:
    direct = folder / name
    if direct.is_file():
        return direct
    matches = list(folder.glob(Path(name).stem + ".*"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one match for {name} in {folder}: {matches}")
    return matches[0]


def load_progress(path: Path, category: str) -> dict[str, dict]:
    records: dict[str, dict] = {}
    if not path.is_file():
        return records
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        validate(row["annotation"], category)
        records[row["id"]] = row["annotation"]
    return records


def validate(record: dict, category: str) -> None:
    if set(record) != {"person", "clothing"}:
        raise ValueError(f"unexpected top-level fields: {sorted(record)}")
    for section in ("person", "clothing"):
        wanted = set(FIELDS[category][section])
        got = set(record[section])
        if got != wanted:
            raise ValueError(f"{section} fields mismatch; expected {wanted}, got {got}")
        if not all(isinstance(value, str) and value.strip() for value in record[section].values()):
            raise ValueError(f"{section} contains blank values")


def annotation_instruction(category: str) -> str:
    schema = json.dumps({
        "person": {key: "value" for key in FIELDS[category]["person"]},
        "clothing": {key: "value" for key in FIELDS[category]["clothing"]},
    }, ensure_ascii=False)
    return f"""You annotate virtual try-on data. Category: {category}.
Image 1 is a person wearing the target garment. Image 2 is the isolated flat-lay target garment.
Infer pose and how the garment is worn from image 1. Infer garment category, material, neckline,
sleeve and length primarily from image 2. Do not describe background, identity, ethnicity, logos,
or unrelated accessories. Use concise lower-case English. For an unclear visual property, use
\"not visible\" instead of inventing it.
Return JSON only, with exactly this structure and no Markdown:
{schema}"""


def extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def prepare_image(path: Path, max_pixels: int) -> Image.Image:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    width, height = image.size
    if width * height > max_pixels:
        scale = (max_pixels / (width * height)) ** 0.5
        image = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    return image


def atomic_write(path: Path, records: dict[str, dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--category", choices=tuple(FIELDS), required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-pixels", type=int, default=393216)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    split_root = args.data_root / args.category / args.split
    output = args.output or split_root / "gpt4o.json"
    progress = output.with_suffix(".progress.jsonl")
    pairs = []
    for line in pair_file(split_root, args.split).read_text(encoding="utf-8").splitlines():
        if line.strip():
            person_name, cloth_name = line.split()
            identifier = Path(person_name).stem.rsplit("_", 1)[0]
            pairs.append((identifier, person_name, cloth_name))
    if args.limit is not None:
        pairs = pairs[:args.limit]

    records = load_progress(progress, args.category)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device, local_files_only=True,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    prompt = annotation_instruction(args.category)
    progress.parent.mkdir(parents=True, exist_ok=True)
    failure_path = output.with_suffix(".failures.jsonl")

    generated_count = 0
    with progress.open("a", encoding="utf-8") as handle:
        for number, (identifier, person_name, cloth_name) in enumerate(pairs, 1):
            if identifier in records:
                continue
            for attempt in range(args.retries + 1):
                try:
                    person = prepare_image(find_image(split_root / "image", person_name), args.max_pixels)
                    cloth = prepare_image(find_image(split_root / "cloth", cloth_name), args.max_pixels)
                    messages = [{"role": "user", "content": [
                        {"type": "image", "image": person},
                        {"type": "image", "image": cloth},
                        {"type": "text", "text": prompt},
                    ]}]
                    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[chat], images=[person, cloth], return_tensors="pt", padding=True).to(args.device)
                    with torch.inference_mode():
                        tokens = model.generate(**inputs, max_new_tokens=420, do_sample=False)
                    answer = processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
                    record = extract_json(answer)
                    validate(record, args.category)
                    break
                except Exception as error:
                    if attempt >= args.retries:
                        with failure_path.open("a", encoding="utf-8") as failures:
                            failures.write(json.dumps({"id": identifier, "error": repr(error)}, ensure_ascii=False) + "\n")
                        print(f"FAILED {identifier}: {error}", flush=True)
                        record = None
                    else:
                        print(f"RETRY {identifier} ({attempt + 1}/{args.retries}): {error}", flush=True)
            if record is None:
                continue
            row = {"id": identifier, "annotation": record}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            records[identifier] = record
            generated_count += 1
            print(f"[{number}/{len(pairs)}] {identifier}", flush=True)
            if generated_count % args.checkpoint_every == 0:
                atomic_write(output, dict(sorted(records.items())))

    atomic_write(output, dict(sorted(records.items())))
    print(f"Wrote {len(records)} records to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
