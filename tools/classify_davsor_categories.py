#!/usr/bin/env python3
"""Classify DAVSOR salient-object categories at video level with Qwen3-VL."""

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


ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "davsor"
DEFAULT_OUTPUT = ROOT / "output/davsor_object_categories.jsonl"
API_URL = "https://www.autodl.art/api/v1/chat/completions"
CATEGORIES = ["人", "动物", "交通工具", "建筑", "人造物体", "自然物体", "其它"]
PROMPT = """你正在标注视频显著性排序数据集。输入是一段视频中按时间顺序均匀抽取的帧，组成一张联系表。每个小图中，红色半透明区域是数据集标注的显著对象。

任务：识别所有红色区域覆盖的对象类别。只分类红色区域；忽略未被红色覆盖的任何前景和背景对象。综合所有小图后去重。

类别只能从以下封闭列表中选择：人、动物、交通工具、建筑、人造物体、自然物体、其它。

仅返回合法 JSON，不要解释，不要 Markdown。格式：{"salient_object_categories":["类别"]}"""


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def sorted_pngs(path: Path) -> list[Path]:
    return sorted(path.glob("*.png"), key=lambda p: (int(p.stem) if p.stem.isdigit() else 10**9, p.name))


def sample_pairs(video_dir: Path, count: int) -> list[tuple[Path, Path]]:
    image_dir = video_dir / "Imgs"
    mask_dir = video_dir / "GT_instance_level"
    pairs = [(p, mask_dir / p.name) for p in sorted_pngs(image_dir) if (mask_dir / p.name).is_file()]
    if not pairs:
        raise ValueError("no matching image/mask pairs")
    n = min(count, len(pairs))
    indices = [round(i * (len(pairs) - 1) / max(n - 1, 1)) for i in range(n)]
    return [pairs[i] for i in indices]


def overlay_tile(image_path: Path, mask_path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(image_path).convert("RGBA")
    mask = Image.open(mask_path).convert("RGB")
    if image.size != mask.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    alpha = Image.new("L", mask.size)
    alpha.putdata([120 if pixel != (0, 0, 0) else 0 for pixel in mask.getdata()])
    overlay = Image.new("RGBA", image.size, (255, 0, 0, 0))
    overlay.putalpha(alpha)
    tile = Image.alpha_composite(image, overlay).convert("RGB")
    tile.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "black")
    canvas.paste(tile, ((size[0] - tile.width) // 2, (size[1] - tile.height) // 2))
    ImageDraw.Draw(canvas).text((4, 4), image_path.stem, fill="white", stroke_width=2, stroke_fill="black")
    return canvas


def contact_sheet_data_url(pairs: list[tuple[Path, Path]]) -> str:
    tile_size = (320, 180)
    columns = 4
    rows = (len(pairs) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_size[0], rows * tile_size[1]), "black")
    for index, (image_path, mask_path) in enumerate(pairs):
        tile = overlay_tile(image_path, mask_path, tile_size)
        sheet.paste(tile, ((index % columns) * tile_size[0], (index // columns) * tile_size[1]))
    output = io.BytesIO()
    sheet.save(output, format="JPEG", quality=90)
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def parse_categories(content: str) -> list[str]:
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in response: {content[:300]}")
    data = json.loads(match.group(0))
    categories = data.get("salient_object_categories")
    if not isinstance(categories, list) or not categories:
        raise ValueError(f"invalid category list: {content[:300]}")
    invalid = [item for item in categories if item not in CATEGORIES]
    if invalid:
        raise ValueError(f"out-of-taxonomy categories {invalid}: {content[:300]}")
    return [category for category in CATEGORIES if category in categories]


def classify(session: requests.Session, api_key: str, data_url: str, retries: int = 4) -> list[str]:
    payload = {
        "model": "qwen3-vl-plus",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}],
        "temperature": 0,
        "max_tokens": 100,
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
            content = response.json()["choices"][0]["message"]["content"]
            return parse_categories(content)
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(str(last_error))


def load_completed(path: Path) -> set[tuple[str, str]]:
    completed = set()
    if not path.exists():
        return completed
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
            completed.add((item["split"], item["video_id"]))
        except (json.JSONDecodeError, KeyError):
            continue
    return completed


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
    for split_dir in ("Training_Set", "Validation_Set", "Testing_Set"):
        for video_dir in sorted((DATASET_ROOT / split_dir).glob("select_*")):
            if (video_dir / "Imgs").is_dir() and (video_dir / "GT_instance_level").is_dir():
                videos.append((split_dir, video_dir))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed(args.output)
    pending = [(split, path) for split, path in videos if (split, path.name) not in completed]
    if args.limit is not None:
        pending = pending[:args.limit]
    print(f"total={len(videos)} completed={len(completed)} pending_this_run={len(pending)}", flush=True)

    session = requests.Session()
    session.trust_env = False
    failures = 0
    with args.output.open("a", encoding="utf-8") as output_file:
        for number, (split, video_dir) in enumerate(pending, 1):
            try:
                pairs = sample_pairs(video_dir, args.frames)
                categories = classify(session, api_key, contact_sheet_data_url(pairs))
                record = {"split": split, "video_id": video_dir.name, "salient_object_categories": categories}
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                output_file.flush()
                print(f"[{number}/{len(pending)}] {split}/{video_dir.name}: {','.join(categories)}", flush=True)
            except Exception as error:
                failures += 1
                print(f"[{number}/{len(pending)}] FAILED {split}/{video_dir.name}: {error}", flush=True)
    print(f"finished={len(pending) - failures} failed={failures} output={args.output}", flush=True)


if __name__ == "__main__":
    main()
