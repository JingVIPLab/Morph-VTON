#!/usr/bin/env python3
"""Generate structured DressCode prompts with a vision-language model.

The schema follows the category-specific attributes in the MorphVTONPipeline
appendix and adopts PROMO's strict-schema idea.  Each request receives a
person image and its paired flat-lay garment image.  The output contains
MorphVTONPipeline-compatible ``person`` and ``clothing`` dictionaries plus two
ready-to-train strings: ``full_prompt`` and ``cloth_prompt``.

Example:
    python scripts/generate_dresscode_prompts.py \
      --data-root /home/wtz/reproduction/dataset/DresserCode_organized \
      --category upper_body --split train --model gpt-4o \
      --output upper_body/train/gpt4o_prompts.json

Set OPENAI_API_KEY before running.  An OpenAI-compatible endpoint can be used
with --base-url.  The JSONL progress file makes interrupted runs resumable.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any

CATEGORIES = ("upper_body", "lower_body", "dresses")

PERSON_FIELDS = {
    "upper_body": {
        "body shape": "one concise visual descriptor",
        "fit of upper cloth": "tight, fitted, regular, relaxed, or loose",
        "gender": "man or woman, based only on visible presentation",
        "hair length": "short phrase, such as short or shoulder-length",
        "sleeve rolling style": (
            "sleeveless, short sleeve, long sleeves down, or long sleeves rolled up"
        ),
        "pose": "concise description of body pose",
        "hand pose": "concise description of both hands",
        "tucking style": "untucked, fully tucked, or French tucked",
    },
    "lower_body": {
        "body shape": "one concise visual descriptor",
        "fit of lower cloth": "tight, fitted, regular, relaxed, or loose",
        "length of lower cloth": "mini, short, knee, midi, ankle, or full length",
        "gender": "man or woman, based only on visible presentation",
        "pants rolling style": "skirt, not rolled up, or rolled up",
        "pose": "concise description of body pose",
        "hand pose": "concise description of both hands",
        "tucking style": "untucked, fully tucked, or French tucked",
    },
    "dresses": {
        "body shape": "one concise visual descriptor",
        "fit of dresses": "tight, fitted, regular, relaxed, loose, or flowy",
        "length of dresses": "mini, short, knee, midi, ankle, or long",
        "gender": "man or woman, based only on visible presentation",
        "hair length": "short phrase, such as short or shoulder-length",
        "pose": "concise description of body pose",
        "hand pose": "concise description of both hands",
    },
}

CLOTHING_FIELDS = {
    "upper_body": {
        "upper cloth category": "specific garment type; do not answer merely 'top'",
        "material": "most likely visible material, one concise term",
        "neckline": "specific neckline type",
        "sleeve": "sleeveless, short, three-quarter, or long",
        "upper cloth length": "cropped, waist, hip, or long",
    },
    "lower_body": {
        "lower cloth category": "specific type such as jeans, trousers, skirt, or shorts",
        "material": "most likely visible material, one concise term",
        "lower cloth length": "mini, short, knee, midi, ankle, or full length",
    },
    "dresses": {
        "dresses category": "specific use/style such as casual, workwear, evening, or resort",
        "material": "most likely visible material, one concise term",
        "neckline": "specific neckline type",
        "dress length": "mini, short, knee, midi, ankle, or long",
        "sleeve": "sleeveless, short, three-quarter, or long",
    },
}


def object_schema(fields: dict[str, str]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            key: {"type": "string", "description": description}
            for key, description in fields.items()
        },
        "required": list(fields),
    }


def response_schema(category: str) -> dict[str, Any]:
    return {
        "name": f"dresscode_{category}_annotation",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "person": object_schema(PERSON_FIELDS[category]),
                "clothing": object_schema(CLOTHING_FIELDS[category]),
                "full_prompt": {
                    "type": "string",
                    "description": "Natural English prompt combining person and target garment attributes.",
                },
                "cloth_prompt": {
                    "type": "string",
                    "description": "Short natural English description of only the flat-lay target garment.",
                },
            },
            "required": ["person", "clothing", "full_prompt", "cloth_prompt"],
        },
    }


def system_prompt(category: str) -> str:
    return (
        "You are a precise fashion-image annotator for virtual try-on training. "
        f"The requested DressCode category is {category}. The first image is a person "
        "wearing the paired garment; the second is the isolated flat-lay target garment. "
        "Infer person/body/pose/wearing-style fields from the person image. Infer garment "
        "identity, material, neckline, sleeve and length from the flat-lay image, using the "
        "person image only to resolve genuine ambiguity. Do not describe the background, "
        "face identity, ethnicity, attractiveness, accessories unrelated to the target "
        "garment, logos, or text. Do not invent details that are not visually supported. "
        "Use concise lower-case English values. Return only schema-compliant JSON."
    )


def encode_image(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def find_image(folder: Path, name: str) -> Path:
    exact = folder / name
    if exact.is_file():
        return exact
    stem = Path(name).stem
    matches = [path for path in folder.glob(stem + ".*") if path.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one image for {stem} in {folder}; found {matches}")
    return matches[0]


def read_pairs(data_root: Path, category: str, split: str) -> list[tuple[str, str]]:
    candidates = [
        data_root / category / split / f"{split}_pairs.txt",
        data_root / category / split / ("train_pairs.txt" if split == "train" else "test_pairs_paired.txt"),
        data_root.parent / "DresserCode" / category / ("train_pairs.txt" if split == "train" else "test_pairs_paired.txt"),
    ]
    pair_path = next((path for path in candidates if path.is_file()), None)
    if pair_path is None:
        raise FileNotFoundError(f"Pair list not found. Checked: {candidates}")
    pairs = []
    for number, line in enumerate(pair_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"Malformed pair at {pair_path}:{number}: {line}")
        pairs.append((fields[0], fields[1]))
    return pairs


def load_caption_hints(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Caption hints must be a JSON object: {path}")
    return value


def normalize_json_text(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise TypeError("Model output must be a JSON object")
    return value


def validate_record(record: dict[str, Any], category: str) -> None:
    expected = {"person", "clothing", "full_prompt", "cloth_prompt"}
    if set(record) != expected:
        raise ValueError(f"Top-level keys must be {sorted(expected)}, got {sorted(record)}")
    for section, fields in (
        ("person", PERSON_FIELDS[category]),
        ("clothing", CLOTHING_FIELDS[category]),
    ):
        if set(record[section]) != set(fields):
            raise ValueError(
                f"{section} keys must be {sorted(fields)}, got {sorted(record[section])}"
            )
        if any(not isinstance(value, str) or not value.strip() for value in record[section].values()):
            raise ValueError(f"{section} contains an empty or non-string value")
    for key in ("full_prompt", "cloth_prompt"):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"{key} must be a non-empty string")


def request_annotation(client, model: str, category: str, person: Path, cloth: Path,
                       hint: Any, max_retries: int) -> dict[str, Any]:
    hint_text = ""
    if hint:
        hint_text = (
            " Existing garment captions are provided only as fallible hints; verify them "
            f"against the images: {json.dumps(hint, ensure_ascii=False)}"
        )
    content = [
        {"type": "text", "text": "Annotate this paired sample." + hint_text},
        {"type": "text", "text": "PERSON IMAGE:"},
        {"type": "image_url", "image_url": {"url": encode_image(person), "detail": "low"}},
        {"type": "text", "text": "FLAT-LAY TARGET GARMENT IMAGE:"},
        {"type": "image_url", "image_url": {"url": encode_image(cloth), "detail": "high"}},
    ]
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt(category)},
                    {"role": "user", "content": content},
                ],
                response_format={"type": "json_schema", "json_schema": response_schema(category)},
            )
            record = normalize_json_text(response.choices[0].message.content)
            validate_record(record, category)
            return record
        except Exception:
            if attempt >= max_retries:
                raise
            time.sleep(min(30.0, 2.0 ** attempt + random.random()))
    raise AssertionError("unreachable")


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_progress(path: Path) -> dict[str, Any]:
    records = {}
    if not path.is_file():
        return records
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        validate_record(item["annotation"], item["category"])
        records[item["id"]] = item["annotation"]
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--category", choices=CATEGORIES, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--caption-hints", type=Path)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    split_root = args.data_root / args.category / args.split
    output = args.output or split_root / "gpt4o_prompts.json"
    progress = output.with_suffix(".progress.jsonl")
    caption_hints = args.caption_hints or split_root / "captions_merged.json"
    hints = load_caption_hints(caption_hints)
    completed = load_progress(progress)

    if args.validate_only:
        final = json.loads(output.read_text(encoding="utf-8"))
        for record in final.values():
            validate_record(record, args.category)
        print(f"Validated {len(final)} records in {output}")
        return 0

    pairs = read_pairs(args.data_root, args.category, args.split)
    if args.limit is not None:
        pairs = pairs[:args.limit]
    jobs = []
    for person_name, cloth_name in pairs:
        identifier = Path(person_name).stem.rsplit("_", 1)[0]
        if identifier in completed:
            continue
        person = find_image(split_root / "image", person_name)
        cloth = find_image(split_root / "cloth", cloth_name)
        hint = hints.get(identifier)
        jobs.append((identifier, person, cloth, hint))

    if args.dry_run:
        print(json.dumps({
            "category": args.category,
            "split": args.split,
            "model": args.model,
            "pairs": len(pairs),
            "already_complete": len(completed),
            "pending": len(jobs),
            "output": str(output),
            "schema": response_schema(args.category),
            "first_job": ([str(value) for value in jobs[0][:3]] if jobs else None),
        }, ensure_ascii=False, indent=2))
        return 0

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Environment variable {args.api_key_env} is not set")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install the openai package: python -m pip install openai") from exc
    client = OpenAI(api_key=api_key, base_url=args.base_url)
    write_lock = Lock()
    progress.parent.mkdir(parents=True, exist_ok=True)

    def run(job):
        identifier, person, cloth, hint = job
        annotation = request_annotation(
            client, args.model, args.category, person, cloth, hint, args.max_retries
        )
        payload = {"id": identifier, "category": args.category, "annotation": annotation}
        with write_lock, progress.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            handle.flush()
        return identifier, annotation

    failures = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        future_to_id = {executor.submit(run, job): job[0] for job in jobs}
        for index, future in enumerate(as_completed(future_to_id), 1):
            identifier = future_to_id[future]
            try:
                key, annotation = future.result()
                completed[key] = annotation
                print(f"[{index}/{len(jobs)}] {key}", flush=True)
            except Exception as exc:
                failures.append((identifier, repr(exc)))
                print(f"FAILED {identifier}: {exc}", file=sys.stderr, flush=True)

    atomic_json(output, dict(sorted(completed.items())))
    if failures:
        failure_path = output.with_suffix(".failures.json")
        atomic_json(failure_path, dict(failures))
        print(f"Completed {len(completed)}; {len(failures)} failed. See {failure_path}")
        return 2
    print(f"Wrote {len(completed)} annotations to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
