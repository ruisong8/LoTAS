# Copyright (c) Facebook, Inc. and its affiliates.
import copy
import logging
import os
import re
from collections import defaultdict

import numpy as np
import pycocotools.mask as mask_util
import torch
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T
from detectron2.projects.point_rend import ColorAugSSDTransform
from detectron2.structures import BitMasks, Instances, polygons_to_bitmask

__all__ = [
    "DAVSORTemporalInstanceDatasetMapper",
    "build_davsor_temporal_clips",
    "build_rvsod_temporal_clips",
]


def _video_id(record):
    if "video_id" in record:
        return record["video_id"]
    if "davsor_image_id" in record:
        parts = str(record["davsor_image_id"]).split("/")
        if len(parts) >= 2:
            return parts[1]
    file_name = record["file_name"]
    return os.path.basename(os.path.dirname(os.path.dirname(file_name)))


def _frame_id(record):
    if "frame_id" in record:
        return record["frame_id"]
    if "davsor_image_id" in record:
        return str(record["davsor_image_id"]).split("/")[-1]
    return os.path.splitext(os.path.basename(record["file_name"]))[0]


def _frame_sort_key(record):
    frame_id = str(_frame_id(record))
    match = re.search(r"(\d+)$", frame_id)
    if match:
        return (0, int(match.group(1)), frame_id)
    return (1, frame_id)


def _build_temporal_clips(dataset_dicts, clip_len=3, clip_stride=1, pad_short_videos=False):
    videos = defaultdict(list)
    for record in dataset_dicts:
        videos[_video_id(record)].append(record)

    clips = []
    for video_id in sorted(videos):
        frames = sorted(videos[video_id], key=_frame_sort_key)
        if len(frames) < clip_len:
            if not pad_short_videos:
                continue
            clip_frames = [copy.deepcopy(item) for item in frames]
            clip_frames.extend(copy.deepcopy(frames[-1]) for _ in range(clip_len - len(frames)))
            clips.append(
                {
                    "video_id": video_id,
                    "frame_ids": [_frame_id(item) for item in clip_frames],
                    "is_first_clip": True,
                    "height": clip_frames[0]["height"],
                    "width": clip_frames[0]["width"],
                    "frames": clip_frames,
                    "num_real_frames": len(frames),
                }
            )
            continue
        for start in range(0, len(frames) - clip_len + 1, clip_stride):
            clip_frames = [copy.deepcopy(item) for item in frames[start : start + clip_len]]
            clips.append(
                {
                    "video_id": video_id,
                    "frame_ids": [_frame_id(item) for item in clip_frames],
                    "is_first_clip": start == 0,
                    "height": clip_frames[0]["height"],
                    "width": clip_frames[0]["width"],
                    "frames": clip_frames,
                    "num_real_frames": clip_len,
                }
            )
    if not clips:
        raise ValueError(
            f"No temporal clips were built. clip_len={clip_len}, clip_stride={clip_stride}, videos={len(videos)}"
        )
    return clips


def build_davsor_temporal_clips(dataset_dicts, clip_len=3, clip_stride=1):
    return _build_temporal_clips(dataset_dicts, clip_len, clip_stride, pad_short_videos=False)


def build_rvsod_temporal_clips(dataset_dicts, clip_len=3, clip_stride=1):
    clips = _build_temporal_clips(dataset_dicts, clip_len, clip_stride, pad_short_videos=True)
    for clip in clips:
        ignored_indices = {0}
        ignored_indices.update(range(clip.get("num_real_frames", clip_len), len(clip["frames"])))
        for frame_index in ignored_indices:
            for annotation in clip["frames"][frame_index].get("annotations", []):
                annotation["change"] = -1
    return clips


class DAVSORTemporalInstanceDatasetMapper:
    @configurable
    def __init__(self, is_train=True, *, augmentations, image_format, size_divisibility):
        assert is_train, "DAVSORTemporalInstanceDatasetMapper is only intended for training."
        self.is_train = is_train
        self.tfm_gens = augmentations
        self.img_format = image_format
        self.size_divisibility = size_divisibility

        logger = logging.getLogger(__name__)
        logger.info(f"[{self.__class__.__name__}] Augmentations used in training: {augmentations}")

    @classmethod
    def from_config(cls, cfg, is_train=True):
        augs = [
            T.ResizeShortestEdge(
                cfg.INPUT.MIN_SIZE_TRAIN,
                cfg.INPUT.MAX_SIZE_TRAIN,
                cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING,
            )
        ]
        if cfg.INPUT.CROP.ENABLED:
            augs.append(T.RandomCrop(cfg.INPUT.CROP.TYPE, cfg.INPUT.CROP.SIZE))
        if cfg.INPUT.COLOR_AUG_SSD:
            augs.append(ColorAugSSDTransform(img_format=cfg.INPUT.FORMAT))
        augs.append(T.RandomFlip())
        return {
            "is_train": is_train,
            "augmentations": augs,
            "image_format": cfg.INPUT.FORMAT,
            "size_divisibility": cfg.INPUT.SIZE_DIVISIBILITY,
        }

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        frames = dataset_dict.pop("frames")
        if not frames:
            raise ValueError("Temporal clip has no frames.")

        first_image = utils.read_image(frames[0]["file_name"], format=self.img_format)
        utils.check_image_size(frames[0], first_image)
        aug_input = T.AugInput(first_image)
        aug_input, transforms = T.apply_transform_gens(self.tfm_gens, aug_input)
        transformed_images = [aug_input.image]
        for frame in frames[1:]:
            image = utils.read_image(frame["file_name"], format=self.img_format)
            utils.check_image_size(frame, image)
            transformed_images.append(transforms.apply_image(image))

        images = []
        instances = []
        heights = []
        widths = []
        file_names = []
        for frame, image in zip(frames, transformed_images):
            annos = self._transform_annotations(frame, transforms, image.shape[:2])
            masks = self._annotations_to_masks(annos, image.shape[:2])
            image = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
            masks = [torch.from_numpy(np.ascontiguousarray(x)) for x in masks]
            classes = torch.tensor([int(obj["category_id"]) for obj in annos], dtype=torch.int64)
            changes = torch.tensor([int(obj.get("change", -1)) for obj in annos], dtype=torch.int64)

            if self.size_divisibility > 0:
                image_size = (image.shape[-2], image.shape[-1])
                padding_size = [
                    0,
                    self.size_divisibility - image_size[1],
                    0,
                    self.size_divisibility - image_size[0],
                ]
                image = F.pad(image, padding_size, value=128).contiguous()
                masks = [F.pad(x, padding_size, value=0).contiguous() for x in masks]

            image_shape = (image.shape[-2], image.shape[-1])
            instance = Instances(image_shape)
            instance.gt_classes = classes
            instance.gt_changes = changes
            if len(masks) == 0:
                instance.gt_masks = torch.zeros((0, image.shape[-2], image.shape[-1]))
            else:
                instance.gt_masks = BitMasks(torch.stack(masks)).tensor

            images.append(image)
            instances.append(instance)
            heights.append(frame.get("height", image_shape[0]))
            widths.append(frame.get("width", image_shape[1]))
            file_names.append(frame["file_name"])

        dataset_dict["images"] = torch.stack(images, dim=0)
        dataset_dict["instances"] = instances
        dataset_dict["heights"] = heights
        dataset_dict["widths"] = widths
        dataset_dict["file_names"] = file_names
        return dataset_dict

    @staticmethod
    def _transform_annotations(frame, transforms, image_shape):
        assert "annotations" in frame
        for anno in frame["annotations"]:
            anno.pop("keypoints", None)
        return [
            utils.transform_instance_annotations(obj, transforms, image_shape)
            for obj in frame.pop("annotations")
            if obj.get("iscrowd", 0) == 0
        ]

    @staticmethod
    def _annotations_to_masks(annos, image_shape):
        masks = []
        for obj in annos:
            segm = obj["segmentation"]
            if isinstance(segm, list):
                masks.append(polygons_to_bitmask(segm, *image_shape))
            elif isinstance(segm, dict):
                masks.append(mask_util.decode(segm))
            elif isinstance(segm, np.ndarray):
                assert segm.ndim == 2, f"Expect segmentation of 2 dimensions, got {segm.ndim}."
                masks.append(segm)
            else:
                raise ValueError(f"Cannot convert segmentation of type '{type(segm)}' to BitMasks!")
        return masks
