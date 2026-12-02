# Copyright (c) Facebook, Inc. and its affiliates.
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pycocotools.mask as mask_util
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode

from .register_davsor_sem_seg import (
    DAVSOR_ALLOWED_MASK_VALUES,
    DAVSOR_RANK_VALUES_HIGH_TO_LOW,
)

DAVSOR_INSTANCE_CLASSES = [f"rank_{rank}" for rank in DAVSOR_RANK_VALUES_HIGH_TO_LOW]


def _rank_to_category_id():
    return {rank_value: category_id for category_id, rank_value in enumerate(DAVSOR_RANK_VALUES_HIGH_TO_LOW)}


def _mask_to_bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x0 = int(xs.min())
    y0 = int(ys.min())
    x1 = int(xs.max()) + 1
    y1 = int(ys.max()) + 1
    return [x0, y0, x1, y1]


def _binary_mask_to_rle(mask):
    rle = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    return rle


def _load_davsor_change_annotations(root, split_name):
    annotation_path = Path(root) / "Annotation" / f"{split_name}_binary_static.json"
    if not annotation_path.exists():
        return None

    with annotation_path.open() as f:
        data = json.load(f)

    images = {item["id"]: item["file_name"] for item in data.get("images", [])}
    change_by_frame_rank = {}
    duplicates = []
    invalid_changes = []
    for anno in data.get("annotations", []):
        image_name = images.get(anno.get("image_id"))
        if image_name is None or "rank" not in anno:
            continue
        change = int(anno.get("change", -1))
        if change not in (-1, 0, 1):
            invalid_changes.append((image_name, anno.get("rank"), change))
            continue
        key = (image_name, int(anno["rank"]))
        if key in change_by_frame_rank:
            duplicates.append(key)
        change_by_frame_rank[key] = change

    if invalid_changes:
        raise ValueError(
            f"Invalid DAVSOR change values in {annotation_path}: {invalid_changes[:10]}"
        )
    if duplicates:
        raise ValueError(
            f"Duplicate DAVSOR Annotation entries for the same frame/rank in {annotation_path}: "
            f"{duplicates[:10]}"
        )
    return change_by_frame_rank


def _load_davsor_instance(root, split_name, image_set):
    root = Path(root)
    split_root = root / image_set
    dataset_dicts = []
    rank_to_category_id = _rank_to_category_id()
    change_by_frame_rank = _load_davsor_change_annotations(root, split_name)
    image_id = 0

    if not split_root.exists():
        raise FileNotFoundError(f"DAVSOR split directory does not exist: {split_root}")

    for video_dir in sorted(split_root.iterdir()):
        image_dir = video_dir / "Imgs"
        rank_dir = video_dir / "rank_smooth"
        if not image_dir.is_dir() or not rank_dir.is_dir():
            continue

        for image_path in sorted(image_dir.glob("*.png")):
            rank_path = rank_dir / image_path.name
            if not rank_path.exists():
                continue

            with Image.open(image_path) as image:
                width, height = image.size
            rank_mask = np.asarray(Image.open(rank_path).convert("L"), dtype=np.uint8)
            unknown_values = np.setdiff1d(np.unique(rank_mask), DAVSOR_ALLOWED_MASK_VALUES)
            if unknown_values.size:
                raise ValueError(
                    "DAVSOR rank mask contains unknown pixel values in {}: {}. "
                    "Expected only {}.".format(
                        rank_path,
                        unknown_values.tolist(),
                        DAVSOR_ALLOWED_MASK_VALUES,
                    )
                )

            annotations = []
            annotation_frame_name = f"{video_dir.name}_{image_path.name}"
            for rank_value in DAVSOR_RANK_VALUES_HIGH_TO_LOW:
                instance_mask = rank_mask == rank_value
                if not instance_mask.any():
                    continue
                bbox = _mask_to_bbox(instance_mask)
                if bbox is None:
                    continue
                if change_by_frame_rank is not None:
                    change_key = (annotation_frame_name, int(rank_value))
                    if change_key not in change_by_frame_rank:
                        raise ValueError(
                            f"Missing DAVSOR change annotation for frame/rank {change_key}. "
                            f"Check {root / 'Annotation' / (split_name + '_binary_static.json')}"
                        )
                    change = change_by_frame_rank[change_key]
                else:
                    change = -1
                annotations.append(
                    {
                        "bbox": bbox,
                        "bbox_mode": BoxMode.XYXY_ABS,
                        "category_id": rank_to_category_id[rank_value],
                        "segmentation": _binary_mask_to_rle(instance_mask),
                        "iscrowd": 0,
                        "change": change,
                    }
                )

            dataset_dicts.append(
                {
                    "file_name": str(image_path),
                    "height": height,
                    "width": width,
                    "image_id": image_id,
                    "davsor_image_id": f"{split_name}/{video_dir.name}/{image_path.stem}",
                    "video_id": video_dir.name,
                    "frame_id": image_path.stem,
                    "annotations": annotations,
                }
            )
            image_id += 1

    if not dataset_dicts:
        raise FileNotFoundError(f"No DAVSOR images with rank_smooth masks found under: {split_root}")
    return dataset_dicts


def register_davsor_instance(root):
    splits = {
        "davsor_instance_train": ("train", "Training_Set"),
        "davsor_instance_val": ("val", "Validation_Set"),
        "davsor_instance_test": ("test", "Testing_Set"),
    }
    thing_dataset_id_to_contiguous_id = {i: i for i in range(len(DAVSOR_INSTANCE_CLASSES))}
    for name, (split_name, image_set) in splits.items():
        DatasetCatalog.register(
            name,
            lambda root=root, split_name=split_name, image_set=image_set: _load_davsor_instance(
                root, split_name, image_set
            ),
        )
        MetadataCatalog.get(name).set(
            thing_classes=DAVSOR_INSTANCE_CLASSES,
            thing_dataset_id_to_contiguous_id=thing_dataset_id_to_contiguous_id,
            evaluator_type="davsor_instance",
            image_root=os.path.join(root, image_set),
            rank_values_high_to_low=DAVSOR_RANK_VALUES_HIGH_TO_LOW,
        )


_root = os.getenv("DETECTRON2_DATASETS", "datasets")
_davsor_root = os.path.join(_root, "davsor")
if not os.path.isdir(_davsor_root) and os.path.isdir("davsor"):
    _davsor_root = "davsor"
register_davsor_instance(_davsor_root)
