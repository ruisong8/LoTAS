#!/usr/bin/env python
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.projects.deeplab import add_deeplab_config

from mask2former import add_maskformer2_config


SPLIT_DIRS = {
    "train": "Training_Set",
    "val": "Validation_Set",
    "test": "Testing_Set",
}

CLASS_TO_RANK = np.array([255, 127, 85, 63, 51, 42, 36, 31], dtype=np.uint8)
SORTED_RANK_VALUES = [255, 127, 85, 63, 51, 42, 36, 31, 27, 24, 21, 18, 15, 12, 9, 6, 3]

# Choose one: "rank_pred", "sorted_rank_pred", "score_rank_pred".
OUTPUT_MODE = "score_rank_pred"


def setup_cfg(args):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.MODEL.WEIGHTS = args.weights
    if args.temporal:
        cfg.MODEL.MASK_FORMER.TEMPORAL.ENABLED = True
    cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON = False
    cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON = True
    cfg.freeze()
    return cfg


def iter_images(davsor_root, split):
    split_root = Path(davsor_root) / SPLIT_DIRS[split]
    if not split_root.is_dir():
        raise FileNotFoundError(f"DAVSOR split directory does not exist: {split_root}")

    for video_dir in sorted(split_root.iterdir()):
        image_dir = video_dir / "Imgs"
        if not image_dir.is_dir():
            continue
        for image_path in sorted(image_dir.glob("*.png")):
            yield video_dir.name, image_path


def filtered_instances(instances, score_threshold, min_area):
    if len(instances) == 0:
        return []

    masks = instances.pred_masks.detach().cpu().numpy().astype(bool)
    classes = instances.pred_classes.detach().cpu().numpy().astype(int)
    scores = instances.scores.detach().cpu().numpy().astype(float)
    if instances.has("saliency_scores"):
        saliency_scores = instances.saliency_scores.detach().cpu().numpy().astype(float)
    else:
        saliency_scores = (len(CLASS_TO_RANK) - classes).astype(float)

    kept = []
    for index, (mask, cls, score, saliency_score) in enumerate(zip(masks, classes, scores, saliency_scores)):
        area = int(mask.sum())
        if cls < 0 or cls >= len(CLASS_TO_RANK):
            continue
        if score < score_threshold or area < min_area:
            continue
        kept.append(
            {
                "index": index,
                "mask": mask,
                "class": cls,
                "score": score,
                "saliency_score": saliency_score,
                "area": area,
            }
        )
    return kept


def paint_instances(shape, instances, value_for_instance):
    output = np.zeros(shape, dtype=np.uint8)
    # Low-confidence masks are painted first, so stronger masks win overlaps.
    for instance in sorted(instances, key=lambda item: item["score"]):
        output[instance["mask"]] = value_for_instance(instance)
    return output


def original_rank_map(shape, instances):
    return paint_instances(shape, instances, lambda item: int(CLASS_TO_RANK[item["class"]]))


def sorted_rank_map(shape, instances):
    sorted_instances = sorted(instances, key=lambda item: (-item["saliency_score"], -item["score"], -item["area"]))
    rank_by_index = {}
    for order, instance in enumerate(sorted_instances):
        if order < len(SORTED_RANK_VALUES):
            rank_value = SORTED_RANK_VALUES[order]
        else:
            rank_value = max(1, SORTED_RANK_VALUES[-1] - 3 * (order - len(SORTED_RANK_VALUES) + 1))
        rank_by_index[instance["index"]] = rank_value
    return paint_instances(shape, instances, lambda item: rank_by_index[item["index"]])


def score_rank_map(shape, instances):
    sorted_instances = sorted(instances, key=lambda item: (-item["score"], -item["area"]))
    rank_by_index = {}
    for order, instance in enumerate(sorted_instances):
        if order < len(SORTED_RANK_VALUES):
            rank_value = SORTED_RANK_VALUES[order]
        else:
            rank_value = max(1, SORTED_RANK_VALUES[-1] - 3 * (order - len(SORTED_RANK_VALUES) + 1))
        rank_by_index[instance["index"]] = rank_value
    return paint_instances(shape, instances, lambda item: rank_by_index[item["index"]])


def save_png(array, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="L").save(path)


def parse_args():
    parser = argparse.ArgumentParser("Export DAVSOR rank maps from Mask2Former instance predictions.")
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--davsor-root", default=os.getenv("DAVSOR_ROOT", "davsor"))
    parser.add_argument("--split", choices=sorted(SPLIT_DIRS), default="test")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--min-area", type=int, default=16)
    parser.add_argument("--temporal", action="store_true", help="Carry temporal memory within each DAVSOR video.")
    parser.add_argument("--opts", nargs=argparse.REMAINDER, default=[])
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
    cfg = setup_cfg(args)
    temporal_enabled = bool(cfg.MODEL.MASK_FORMER.TEMPORAL.ENABLED)
    predictor = DefaultPredictor(cfg)

    output_root = Path(args.output_dir) / OUTPUT_MODE
    print(f"Output mode: {OUTPUT_MODE}; destination: {output_root}")

    count = 0
    current_video = None
    for video_name, image_path in iter_images(args.davsor_root, args.split):
        if temporal_enabled and video_name != current_video:
            if hasattr(predictor.model, "reset_temporal_memory"):
                predictor.model.reset_temporal_memory()
            current_video = video_name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")

        outputs = predictor(image)
        instances = filtered_instances(
            outputs["instances"].to("cpu"),
            score_threshold=args.score_threshold,
            min_area=args.min_area,
        )

        shape = image.shape[:2]
        save_png(make_rank_map(shape, instances), output_root / video_name / image_path.name)

        count += 1
        if count % 500 == 0:
            print(f"Processed {count} images")

    print(f"Processed {count} images")
    print(f"Saved {OUTPUT_MODE} rank maps to: {output_root}")


if __name__ == "__main__":
    main()
