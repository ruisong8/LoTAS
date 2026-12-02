#!/usr/bin/env python
import argparse
import os
import pickle
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.projects.deeplab import add_deeplab_config

from mask2former import add_maskformer2_config
from export_davsor_instance_rank import filtered_instances, save_png


SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test"}

# Choose one: "rank_pred", "sorted_rank_pred", "score_rank_pred".
OUTPUT_MODE = "score_rank_pred"


def setup_cfg(args):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.MODEL.WEIGHTS = args.weights
    cfg.MODEL.MASK_FORMER.TEMPORAL.ENABLED = bool(args.temporal)
    cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON = False
    cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON = True
    cfg.freeze()
    return cfg


def frame_number(path):
    match = re.search(r"_(\d+)$", path.stem)
    if match is None:
        raise ValueError(f"RVSOD frame name does not end in a number: {path}")
    return int(match.group(1))


def iter_images(root, split):
    split_name = SPLIT_NAMES[split]
    annotation_path = root / "RVSOD" / f"{split_name}.pkl"
    with annotation_path.open("rb") as handle:
        records = pickle.load(handle)
    images = []
    for record in records:
        source_path = Path(record["file_name"])
        image_path = root / split_name / "img" / source_path.parent.name / source_path.name
        if not image_path.is_file():
            raise FileNotFoundError(f"RVSOD image does not exist: {image_path}")
        images.append((source_path.parent.name, frame_number(image_path), image_path))
    for video_id, _, image_path in sorted(images, key=lambda item: (item[0], item[1])):
        yield video_id, image_path


def order_spread_map(shape, instances, key_fn):
    output = np.zeros(shape, dtype=np.uint8)
    if not instances:
        return output

    ranked = sorted(instances, key=key_fn)
    num_instances = len(ranked)

    values_by_index = {}
    for order, instance in enumerate(ranked):
        value = int(round(255.0 * (num_instances - order) / num_instances))
        value = max(1, min(255, value))
        values_by_index[instance["index"]] = value

    # Resolve overlaps in favor of the more confident instance.
    for instance in sorted(instances, key=lambda item: item["score"]):
        output[instance["mask"]] = values_by_index[instance["index"]]
    return output


def original_rank_map(shape, instances):
    return order_spread_map(
        shape,
        instances,
        key_fn=lambda item: (item["class"], -item["score"], -item["area"]),
    )


def sorted_rank_map(shape, instances):
    return order_spread_map(
        shape,
        instances,
        key_fn=lambda item: (-item["saliency_score"], -item["score"], -item["area"]),
    )


def score_rank_map(shape, instances):
    return order_spread_map(
        shape,
        instances,
        key_fn=lambda item: (-item["score"], -item["area"]),
    )


def parse_args():
    parser = argparse.ArgumentParser("Export RVSOD rank maps from Mask2Former instance predictions.")
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--rvsod-root", default=os.getenv("RVSOD_ROOT", "RVSOD"))
    parser.add_argument("--split", choices=sorted(SPLIT_NAMES), default="test")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--min-area", type=int, default=16)
    parser.add_argument("--temporal", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    rank_map_functions = {
        "rank_pred": original_rank_map,
        "sorted_rank_pred": sorted_rank_map,
        "score_rank_pred": score_rank_map,
    }
    if OUTPUT_MODE not in rank_map_functions:
        raise ValueError(f"Unknown OUTPUT_MODE: {OUTPUT_MODE!r}")
    make_rank_map = rank_map_functions[OUTPUT_MODE]
    predictor = DefaultPredictor(setup_cfg(args))
    output_root = Path(args.output_dir) / OUTPUT_MODE
    print(f"Output mode: {OUTPUT_MODE}; destination: {output_root}")
    count = 0
    current_video = None
    for video_id, image_path in iter_images(Path(args.rvsod_root), args.split):
        if args.temporal and video_id != current_video:
            predictor.model.reset_temporal_memory()
            current_video = video_id
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")
        instances = filtered_instances(
            predictor(image)["instances"].to("cpu"), args.score_threshold, args.min_area
        )
        output_name = f"{image_path.stem}.png"
        shape = image.shape[:2]
        save_png(make_rank_map(shape, instances), output_root / video_id / output_name)
        count += 1
        if count % 500 == 0:
            print(f"Processed {count} images")
    print(f"Processed {count} images; outputs saved under {output_root}")


if __name__ == "__main__":
    main()
