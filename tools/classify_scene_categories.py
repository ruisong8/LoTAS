#!/usr/bin/env python3
"""Classify DAVSOR or RVSOD videos into one primary scene/content category."""

import argparse
import base64
import io
import json
import os
import re
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw

from classify_davsor_categories import ROOT, load_completed, load_dotenv


API_URL = "https://www.autodl.art/api/v1/chat/completions"
CATEGORIES = ["动物", "交通工具", "人造物体", "体育", "人类日常活动", "艺术活动"]
PROMPT = """你正在统计视频数据集的主场景分布。输入是同一视频中按时间顺序均匀抽取的帧，组成一张联系表。请根据整段视频的核心内容选择且只选择一个主场景。

候选类别及判定原则：
1. 动物：动物是核心内容；不包括人，也不包括以骑马竞赛等体育运动为核心的内容。
2. 交通工具：车辆、船、飞机等交通工具本身或交通出行过程是核心内容。
3. 人造物体：建筑、雕像、机器、商品或其他人工制品是核心内容，且没有更主要的人类活动。
4. 体育：比赛、竞技、健身或体育训练，如球类、跑步、游泳、跳水、滑板、骑马比赛。
5. 人类日常活动：人的生活、工作、行走、交流、用餐、购物等普通活动。
6. 艺术活动：舞蹈、演奏、唱歌、戏剧、舞台表演、绘画等艺术创作或表演。

类别只能从以下列表选择：动物、交通工具、人造物体、体育、人类日常活动、艺术活动。
即使内容有重叠，也必须选择最能概括视频核心主题的一项。仅返回合法 JSON，不要解释，不要 Markdown。格式：{"primary_scene":"类别"}"""


def frame_number(path: Path) -> tuple[int, str]:
    suffix = path.stem.rsplit("_", 1)[-1]
    return (int(suffix) if suffix.isdigit() else 10**9, path.name)


def sample_images(video_dir: Path, count: int) -> list[Path]:
    images = sorted(
        (path for path in video_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}),
        key=frame_number,
    )
    if not images:
        raise ValueError("no images")
    n = min(count, len(images))
    indices = [round(i * (len(images) - 1) / max(n - 1, 1)) for i in range(n)]
    return [images[index] for index in indices]


def contact_sheet_data_url(images: list[Path]) -> str:
    tile_size = (320, 180)
    columns = 4
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_size[0], rows * tile_size[1]), "black")
    for index, image_path in enumerate(images):
        image = Image.open(image_path).convert("RGB")
        image.thumbnail(tile_size, Image.Resampling.LANCZOS)
        tile = Image.new("RGB", tile_size, "black")
        tile.paste(image, ((tile_size[0] - image.width) // 2, (tile_size[1] - image.height) // 2))
        ImageDraw.Draw(tile).text((4, 4), image_path.stem, fill="white", stroke_width=2, stroke_fill="black")
        sheet.paste(tile, ((index % columns) * tile_size[0], (index // columns) * tile_size[1]))
    output = io.BytesIO()
    sheet.save(output, format="JPEG", quality=90)
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def parse_scene(content: str) -> str:
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object: {content[:300]}")
    scene = json.loads(match.group(0)).get("primary_scene")
    if scene not in CATEGORIES:
        raise ValueError(f"invalid scene {scene!r}: {content[:300]}")
    return scene


def classify(session: requests.Session, api_key: str, data_url: str, retries: int = 4) -> str:
    payload = {
        "model": "qwen3-vl-plus",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}],
        "temperature": 0,
        "max_tokens": 50,
        "stream": False,
    }
    last_error = None
    for attempt in range(retries):
        try:
            response = session.post(
                API_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=180,
            )
            if not response.ok:
                raise ValueError(f"HTTP {response.status_code}: {response.text[:1000]}")
            return parse_scene(response.json()["choices"][0]["message"]["content"])
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
            last_error = error
            if "DataInspectionFailed" in str(error):
                break
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(str(last_error))


def discover_videos(dataset: str) -> list[tuple[str, Path]]:
    videos = []
    if dataset == "davsor":
        for split in ("Training_Set", "Validation_Set", "Testing_Set"):
            for video_dir in sorted((ROOT / "davsor" / split).glob("select_*")):
                image_dir = video_dir / "Imgs"
                if image_dir.is_dir():
                    videos.append((split, image_dir))
    else:
        for split in ("train", "validation", "test"):
            for image_dir in sorted(path for path in (ROOT / "RVSOD" / split / "img").iterdir() if path.is_dir()):
                videos.append((split, image_dir))
    return videos


def video_id(dataset: str, image_dir: Path) -> str:
    return image_dir.parent.name if dataset == "davsor" else image_dir.name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("davsor", "rvsod"))
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("AUTODL_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise SystemExit("Missing AUTODL_API_KEY in repository-root .env")

    output_path = ROOT / f"output/{args.dataset}_scene_categories.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    videos = discover_videos(args.dataset)
    completed = load_completed(output_path)
    pending = [
        (split, path)
        for split, path in videos
        if (split, video_id(args.dataset, path)) not in completed
    ]
    if args.limit is not None:
        pending = pending[: args.limit]
    print(f"dataset={args.dataset} total={len(videos)} completed={len(completed)} pending_this_run={len(pending)}", flush=True)

    session = requests.Session()
    session.trust_env = False
    failures = 0
    fallbacks = 0
    with output_path.open("a", encoding="utf-8") as output_file:
        for number, (split, image_dir) in enumerate(pending, 1):
            sampled_frame_count = args.frames
            try:
                images = sample_images(image_dir, args.frames)
                try:
                    scene = classify(session, api_key, contact_sheet_data_url(images))
                except RuntimeError as error:
                    if "DataInspectionFailed" not in str(error):
                        raise
                    sampled_frame_count = 1
                    fallbacks += 1
                    center_image = sample_images(image_dir, 3)[1]
                    scene = classify(session, api_key, contact_sheet_data_url([center_image]))
                record = {
                    "split": split,
                    "video_id": video_id(args.dataset, image_dir),
                    "primary_scene": scene,
                    "sampled_frames": sampled_frame_count,
                }
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                output_file.flush()
                print(f"[{number}/{len(pending)}] {split}/{video_id(args.dataset, image_dir)}: {scene}", flush=True)
            except Exception as error:
                failures += 1
                print(f"[{number}/{len(pending)}] FAILED {split}/{image_dir.name}: {error}", flush=True)
    print(f"finished={len(pending)-failures} failed={failures} single_frame_fallbacks={fallbacks} output={output_path}", flush=True)


if __name__ == "__main__":
    main()
