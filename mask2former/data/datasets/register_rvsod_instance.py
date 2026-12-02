# Copyright (c) Facebook, Inc. and its affiliates.
import copy
import os
import pickle
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pycocotools.mask as mask_util

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode


RVSOD_INSTANCE_CLASSES = [f"rank_{rank}" for rank in range(8)]
RVSOD_SPLITS = {
    "rvsod_instance_train": "train",
    "rvsod_instance_val": "validation",
    "rvsod_instance_test": "test",
}


def _frame_number(path):
    match = re.search(r"_(\d+)$", Path(path).stem)
    if match is None:
        raise ValueError(f"RVSOD frame name does not end in a numeric frame id: {path}")
    return int(match.group(1))


def _resolve_image_path(root, split_name, file_name):
    path = Path(file_name)
    candidate = root / split_name / "img" / path.parent.name / path.name
    if not candidate.is_file():
        raise FileNotFoundError(
            f"RVSOD image referenced by the annotation does not exist: {candidate} "
            f"(pickle path: {file_name})"
        )
    return candidate


def _normalized_rle(segmentation, height, width):
    if not isinstance(segmentation, dict):
        raise TypeError(f"Expected an RLE dict, got {type(segmentation).__name__}")
    rle = copy.deepcopy(segmentation)
    if list(rle.get("size", [])) != [height, width]:
        raise ValueError(
            f"RVSOD RLE size {rle.get('size')} does not match image size {[height, width]}"
        )
    return rle


def _decode_masks(record):
    masks = []
    for annotation in record["annotations"]:
        mask = mask_util.decode(annotation["segmentation"]).astype(bool)
        if mask.shape != (record["height"], record["width"]):
            raise ValueError(
                f"Decoded RVSOD mask shape {mask.shape} does not match "
                f"{(record['height'], record['width'])} for {record['file_name']}"
            )
        masks.append(mask)
    return masks


def _assign_instance_changes(records, iou_threshold=0.5):
    videos = defaultdict(list)
    for record in records:
        videos[record["video_id"]].append(record)

    for video_records in videos.values():
        video_records.sort(key=lambda item: item["frame_number"])
        previous_masks = None
        previous_ranks = None
        for record in video_records:
            current_masks = _decode_masks(record)
            current_ranks = [anno["category_id"] for anno in record["annotations"]]
            if previous_masks is None:
                changes = [-1] * len(current_masks)
            else:
                candidates = []
                for current_index, current_mask in enumerate(current_masks):
                    for previous_index, previous_mask in enumerate(previous_masks):
                        intersection = np.logical_and(current_mask, previous_mask).sum()
                        union = np.logical_or(current_mask, previous_mask).sum()
                        iou = float(intersection / union) if union else 0.0
                        if iou > iou_threshold:
                            candidates.append((-iou, current_index, previous_index))

                matches = {}
                used_previous = set()
                for _, current_index, previous_index in sorted(candidates):
                    if current_index in matches or previous_index in used_previous:
                        continue
                    matches[current_index] = previous_index
                    used_previous.add(previous_index)

                changes = []
                for current_index, rank in enumerate(current_ranks):
                    previous_index = matches.get(current_index)
                    changes.append(
                        0 if previous_index is not None and rank == previous_ranks[previous_index] else 1
                    )

            for annotation, change in zip(record["annotations"], changes):
                annotation["change"] = change
            previous_masks = current_masks
            previous_ranks = current_ranks


def load_rvsod_instance(root, split_name):
    root = Path(root)
    annotation_path = root / "RVSOD" / f"{split_name}.pkl"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"RVSOD split annotation does not exist: {annotation_path}")

    with annotation_path.open("rb") as handle:
        raw_records = pickle.load(handle)

    dataset_dicts = []
    for image_index, raw_record in enumerate(raw_records):
        raw_annotations = raw_record.get("annotations", [])
        ranks = raw_record.get("rank", [])
        if len(raw_annotations) != len(ranks):
            raise ValueError(
                f"RVSOD annotation/rank count mismatch for {raw_record.get('file_name')}: "
                f"{len(raw_annotations)} annotations versus {len(ranks)} ranks"
            )

        height = int(raw_record["height"])
        width = int(raw_record["width"])
        image_path = _resolve_image_path(root, split_name, raw_record["file_name"])
        video_id = image_path.parent.name
        frame_number = _frame_number(image_path)
        raw_ranks = [int(rank) for rank in ranks]
        max_rank = max(raw_ranks, default=0)
        annotations = []
        for annotation, raw_rank in zip(raw_annotations, raw_ranks):
            if raw_rank < 0 or raw_rank >= len(RVSOD_INSTANCE_CLASSES):
                raise ValueError(f"Unknown RVSOD rank {raw_rank} in {annotation_path} for {image_path}")
            category_id = max_rank - raw_rank
            if category_id < 0 or category_id >= len(RVSOD_INSTANCE_CLASSES):
                raise ValueError(
                    f"Mapped RVSOD rank {raw_rank} to invalid class {category_id} "
                    f"in {annotation_path} for {image_path}"
                )
            annotations.append(
                {
                    "bbox": [float(value) for value in annotation["bbox"]],
                    "bbox_mode": BoxMode.XYWH_ABS,
                    "segmentation": _normalized_rle(annotation["segmentation"], height, width),
                    "category_id": category_id,
                    "raw_rank": raw_rank,
                    "iscrowd": int(annotation.get("iscrowd", 0)),
                }
            )

        rank_gt_file = root / split_name / "ranking saliency masks" / "img" / video_id / f"{image_path.stem}.png"
        if not rank_gt_file.is_file():
            raise FileNotFoundError(f"RVSOD rank GT does not exist: {rank_gt_file}")
        dataset_dicts.append(
            {
                "file_name": str(image_path),
                "height": height,
                "width": width,
                "image_id": image_index,
                "rvsod_image_id": f"{split_name}/{video_id}/{image_path.stem}",
                "video_id": video_id,
                "frame_id": image_path.stem,
                "frame_number": frame_number,
                "rank_gt_file": str(rank_gt_file),
                "annotations": annotations,
            }
        )

    _assign_instance_changes(dataset_dicts)
    return dataset_dicts


def register_rvsod_instance(root):
    thing_dataset_id_to_contiguous_id = {index: index for index in range(8)}
    for dataset_name, split_name in RVSOD_SPLITS.items():
        DatasetCatalog.register(
            dataset_name,
            lambda root=root, split_name=split_name: load_rvsod_instance(root, split_name),
        )
        MetadataCatalog.get(dataset_name).set(
            thing_classes=RVSOD_INSTANCE_CLASSES,
            thing_dataset_id_to_contiguous_id=thing_dataset_id_to_contiguous_id,
            evaluator_type="rvsod_instance",
            image_root=os.path.join(root, split_name, "img"),
            split_name=split_name,
        )


register_rvsod_instance(os.getenv("RVSOD_ROOT", "RVSOD"))
