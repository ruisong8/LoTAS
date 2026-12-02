#!/usr/bin/env python3
"""Classify RVSOD salient-object categories at video level with Qwen3-VL."""

import argparse
import json
import os
from pathlib import Path

import requests

from classify_davsor_categories import (
    ROOT,
    classify,
    contact_sheet_data_url,
    load_completed,
    load_dotenv,
)


DATASET_ROOT = ROOT / "RVSOD"
DEFAULT_OUTPUT = ROOT / "output/rvsod_object_categories.jsonl"


def frame_number(path: Path) -> tuple[int, str]:
    suffix = path.stem.rsplit("_", 1)[-1]
    return (int(suffix) if suffix.isdigit() else 10**9, path.name)


def sample_pairs(video_dir: Path, mask_dir: Path, count: int) -> list[tuple[Path, Path]]:
    images = sorted(
        (path for path in video_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}),
        key=frame_number,
    )
    pairs = [(path, mask_dir / f"{path.stem}.png") for path in images]
    pairs = [(image, mask) for image, mask in pairs if mask.is_file()]
    if not pairs:
        raise ValueError("no matching image/mask pairs")
    n = min(count, len(pairs))
    indices = [round(i * (len(pairs) - 1) / max(n - 1, 1)) for i in range(n)]
    return [pairs[index] for index in indices]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=12, help="sampled frames per video")
    parser.add_argument("--limit", type=int, help="maximum new videos to process")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("AUTODL_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise SystemExit("Missing AUTODL_API_KEY in repository-root .env")

    videos = []
    for split in ("train", "validation", "test"):
        image_root = DATASET_ROOT / split / "img"
        mask_root = DATASET_ROOT / split / "manually annotated masks"
        for video_dir in sorted(path for path in image_root.iterdir() if path.is_dir()):
            mask_dir = mask_root / video_dir.name
            if mask_dir.is_dir():
                videos.append((split, video_dir, mask_dir))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed(args.output)
    pending = [item for item in videos if (item[0], item[1].name) not in completed]
    if args.limit is not None:
        pending = pending[: args.limit]
    print(f"total={len(videos)} completed={len(completed)} pending_this_run={len(pending)}", flush=True)

    session = requests.Session()
    session.trust_env = False
    failures = 0
    with args.output.open("a", encoding="utf-8") as output_file:
        for number, (split, video_dir, mask_dir) in enumerate(pending, 1):
            try:
                pairs = sample_pairs(video_dir, mask_dir, args.frames)
                categories = classify(session, api_key, contact_sheet_data_url(pairs))
                record = {
                    "split": split,
                    "video_id": video_dir.name,
                    "salient_object_categories": categories,
                }
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                output_file.flush()
                print(f"[{number}/{len(pending)}] {split}/{video_dir.name}: {','.join(categories)}", flush=True)
            except Exception as error:
                failures += 1
                print(f"[{number}/{len(pending)}] FAILED {split}/{video_dir.name}: {error}", flush=True)
    print(f"finished={len(pending) - failures} failed={failures} output={args.output}", flush=True)


if __name__ == "__main__":
    main()
