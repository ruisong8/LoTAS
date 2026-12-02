# Copyright (c) Facebook, Inc. and its affiliates.
import os

import numpy as np
import torch
from PIL import Image

from detectron2.evaluation import SemSegEvaluator


class DAVSORSemSegEvaluator(SemSegEvaluator):
    """Semantic segmentation evaluator that also saves DAVSOR rank maps."""

    CLASS_TO_RANK_VALUE = np.asarray(
        [0, 255, 127, 85, 63, 51, 42, 36, 31, 27], dtype=np.uint8
    )
    QUERY_RANK_VALUES = np.asarray(
        [255, 127, 85, 63, 51, 42, 36, 31, 27, 24, 21, 18, 15, 12, 9, 6, 3],
        dtype=np.uint8,
    )
    QUERY_SALIENCY_LEVELS = torch.tensor(
        [0.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    )
    QUERY_MIN_RANK_PROB = 0.05
    QUERY_MIN_MASK_AREA = 20
    QUERY_MASK_THRESHOLD = 0.5

    def __init__(
        self,
        dataset_name,
        distributed=True,
        output_dir=None,
        save_rank_pred=False,
        save_query_rank_pred=False,
        **kwargs,
    ):
        super().__init__(
            dataset_name,
            distributed=distributed,
            output_dir=output_dir,
            **kwargs,
        )
        if self._num_classes > len(self.CLASS_TO_RANK_VALUE):
            raise ValueError(
                f"DAVSOR rank-map export supports at most {len(self.CLASS_TO_RANK_VALUE)} "
                f"classes, but dataset {dataset_name} has {self._num_classes}."
            )
        self._rank_pred_dir = None
        self._query_rank_pred_dir = None
        if output_dir is not None and save_rank_pred:
            self._rank_pred_dir = os.path.join(output_dir, "rank_pred")
        if output_dir is not None and save_query_rank_pred:
            self._query_rank_pred_dir = os.path.join(output_dir, "query_rank_pred")

    def process(self, inputs, outputs):
        if self._rank_pred_dir is not None or self._query_rank_pred_dir is not None:
            for input_per_image, output_per_image in zip(inputs, outputs):
                if self._rank_pred_dir is not None:
                    pred = (
                        output_per_image["sem_seg"]
                        .argmax(dim=0)
                        .to(self._cpu_device)
                        .numpy()
                        .astype(np.int64)
                    )
                    self._save_rank_prediction(pred, input_per_image, self._rank_pred_dir)

                if (
                    self._query_rank_pred_dir is not None
                    and "query_cls_logits" in output_per_image
                    and "query_masks" in output_per_image
                ):
                    query_rank_pred = self._query_rank_prediction(output_per_image)
                    self._save_rank_prediction(
                        query_rank_pred, input_per_image, self._query_rank_pred_dir, mapped=False
                    )
        super().process(inputs, outputs)

    def _save_rank_prediction(self, pred, input_per_image, save_root, mapped=True):
        if mapped:
            if pred.min() < 0 or pred.max() >= len(self.CLASS_TO_RANK_VALUE):
                raise ValueError(
                    f"Predicted class ids out of DAVSOR export range for "
                    f"{input_per_image['file_name']}: min={pred.min()}, max={pred.max()}"
                )
            pred = self.CLASS_TO_RANK_VALUE[pred]

        video_name, frame_name = self._video_and_frame_name(input_per_image)
        save_path = os.path.join(save_root, video_name, frame_name)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        Image.fromarray(pred.astype(np.uint8), mode="L").save(save_path)

    def _query_rank_prediction(self, output_per_image):
        class_probs = output_per_image["query_cls_logits"].softmax(dim=-1).to(self._cpu_device)
        mask_probs = output_per_image["query_masks"].sigmoid().to(self._cpu_device)

        rank_probs = class_probs[:, 1:9]
        rank_prob_sum = rank_probs.sum(dim=1)
        saliency_levels = self.QUERY_SALIENCY_LEVELS.to(class_probs.device)[: self._num_classes]
        saliency_score = (class_probs[:, : self._num_classes] * saliency_levels).sum(dim=1)
        saliency_score = saliency_score / rank_prob_sum.clamp(min=1e-6)

        mask_binary = mask_probs >= self.QUERY_MASK_THRESHOLD
        mask_area = mask_binary.flatten(1).sum(dim=1)
        keep = (rank_prob_sum >= self.QUERY_MIN_RANK_PROB) & (mask_area >= self.QUERY_MIN_MASK_AREA)

        if keep.sum().item() == 0:
            return np.zeros(mask_probs.shape[-2:], dtype=np.uint8)

        kept_indices = torch.nonzero(keep, as_tuple=False).flatten()
        kept_scores = saliency_score[kept_indices]
        order = torch.argsort(kept_scores, descending=True)
        kept_indices = kept_indices[order]

        max_instances = min(len(kept_indices), len(self.QUERY_RANK_VALUES))
        kept_indices = kept_indices[:max_instances]

        competition = mask_probs[kept_indices] * rank_prob_sum[kept_indices].view(-1, 1, 1)
        owner = competition.argmax(dim=0)
        owner_conf = competition.max(dim=0).values
        owner_mask_prob = mask_probs[kept_indices][owner, torch.arange(mask_probs.shape[-2]).view(-1, 1), torch.arange(mask_probs.shape[-1]).view(1, -1)]
        foreground = (owner_conf > 0) & (owner_mask_prob >= self.QUERY_MASK_THRESHOLD)

        rank_values = torch.from_numpy(self.QUERY_RANK_VALUES[:max_instances]).to(torch.uint8)
        pred = torch.zeros(mask_probs.shape[-2:], dtype=torch.uint8)
        pred[foreground] = rank_values[owner[foreground]]
        return pred.numpy()

    @staticmethod
    def _video_and_frame_name(input_per_image):
        file_name = input_per_image["file_name"]
        frame_name = os.path.basename(file_name)
        image_dir = os.path.basename(os.path.dirname(file_name))
        if image_dir == "Imgs":
            video_name = os.path.basename(os.path.dirname(os.path.dirname(file_name)))
        else:
            image_id = str(input_per_image.get("image_id", ""))
            image_id_parts = image_id.split("/")
            if len(image_id_parts) >= 3:
                video_name = image_id_parts[-2]
            else:
                video_name = os.path.splitext(frame_name)[0]
        return video_name, frame_name
