# Copyright (c) Facebook, Inc. and its affiliates.
import os
from pathlib import Path

import numpy as np
from PIL import Image

from detectron2.data import DatasetCatalog, MetadataCatalog


DAVSOR_RANK_VALUES_HIGH_TO_LOW = [255, 127, 85, 63, 51, 42, 36, 31]
DAVSOR_ALLOWED_MASK_VALUES = [0] + DAVSOR_RANK_VALUES_HIGH_TO_LOW
DAVSOR_SEM_SEG_CLASSES = (
    ["background"]
    + [f"rank_{rank}" for rank in DAVSOR_RANK_VALUES_HIGH_TO_LOW]
    + ["reserved"]
)
DAVSOR_IGNORE_LABEL = 255


def _rank_value_mapping():
    mapping = np.full(256, DAVSOR_IGNORE_LABEL, dtype=np.uint8)
    mapping[0] = 0
    for train_id, rank_value in enumerate(DAVSOR_RANK_VALUES_HIGH_TO_LOW, start=1):
        mapping[rank_value] = train_id
    return mapping


def _convert_rank_mask(rank_path, cache_path):
    rank_path = Path(rank_path)
    cache_path = Path(cache_path)

    mask = np.asarray(Image.open(rank_path).convert("L"), dtype=np.uint8)
    unknown_values = np.setdiff1d(np.unique(mask), DAVSOR_ALLOWED_MASK_VALUES)
    if unknown_values.size:
        raise ValueError(
            "DAVSOR rank mask contains unknown pixel values in {}: {}. "
            "Expected only {}.".format(
                rank_path,
                unknown_values.tolist(),
                DAVSOR_ALLOWED_MASK_VALUES,
            )
        )

    if cache_path.exists() and cache_path.stat().st_mtime >= rank_path.stat().st_mtime:
        return

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_rank_value_mapping()[mask], mode="L").save(cache_path)


def _load_davsor_sem_seg(root, split_name, image_set):
    root = Path(root)
    split_root = root / image_set
    cache_root = root / "sem_seg_rank" / split_name
    dataset_dicts = []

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

            cache_path = cache_root / f"{video_dir.name}_{image_path.name}"
            _convert_rank_mask(rank_path, cache_path)

            with Image.open(image_path) as image:
                width, height = image.size

            dataset_dicts.append(
                {
                    "file_name": str(image_path),
                    "sem_seg_file_name": str(cache_path),
                    "height": height,
                    "width": width,
                    "image_id": f"{split_name}/{video_dir.name}/{image_path.stem}",
                }
            )

    if not dataset_dicts:
        raise FileNotFoundError(f"No DAVSOR images with rank_smooth masks found under: {split_root}")
    return dataset_dicts


def register_davsor_sem_seg(root):
    splits = {
        "davsor_sem_seg_train": ("train", "Training_Set"),
        "davsor_sem_seg_val": ("val", "Validation_Set"),
        "davsor_sem_seg_test": ("test", "Testing_Set"),
    }
    for name, (split_name, image_set) in splits.items():
        DatasetCatalog.register(
            name,
            lambda root=root, split_name=split_name, image_set=image_set: _load_davsor_sem_seg(
                root, split_name, image_set
            ),
        )
        MetadataCatalog.get(name).set(
            stuff_classes=DAVSOR_SEM_SEG_CLASSES,
            evaluator_type="davsor_sem_seg",
            ignore_label=DAVSOR_IGNORE_LABEL,
            rank_values_high_to_low=DAVSOR_RANK_VALUES_HIGH_TO_LOW,
            image_root=os.path.join(root, image_set),
            sem_seg_root=os.path.join(root, "sem_seg_rank", split_name),
        )


_root = os.getenv("DETECTRON2_DATASETS", "datasets")
_davsor_root = os.path.join(_root, "davsor")
if not os.path.isdir(_davsor_root) and os.path.isdir("davsor"):
    _davsor_root = "davsor"
register_davsor_sem_seg(_davsor_root)
