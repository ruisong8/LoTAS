# Copyright (c) Facebook, Inc. and its affiliates.
import logging
from copy import deepcopy
from typing import Callable, Dict, List, Optional, Tuple, Union

import fvcore.nn.weight_init as weight_init
import torch
from torch import nn
from torch.nn import functional as F

from detectron2.config import configurable
from detectron2.layers import Conv2d, ShapeSpec, get_norm
from detectron2.modeling import SEM_SEG_HEADS_REGISTRY

from ..transformer_decoder.maskformer_transformer_decoder import build_transformer_decoder
from ..pixel_decoder.fpn import build_pixel_decoder
from ..temporal_memory import TemporalMemoryEnhancer


@SEM_SEG_HEADS_REGISTRY.register()
class MaskFormerHead(nn.Module):

    _version = 2

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        version = local_metadata.get("version", None)
        if version is None or version < 2:
            # Do not warn if train from scratch
            scratch = True
            logger = logging.getLogger(__name__)
            for k in list(state_dict.keys()):
                newk = k
                if "sem_seg_head" in k and not k.startswith(prefix + "predictor"):
                    newk = k.replace(prefix, prefix + "pixel_decoder.")
                    # logger.debug(f"{k} ==> {newk}")
                if newk != k:
                    state_dict[newk] = state_dict[k]
                    del state_dict[k]
                    scratch = False

            if not scratch:
                logger.warning(
                    f"Weight format of {self.__class__.__name__} have changed! "
                    "Please upgrade your models. Applying automatic conversion now ..."
                )

    @configurable
    def __init__(
        self,
        input_shape: Dict[str, ShapeSpec],
        *,
        num_classes: int,
        pixel_decoder: nn.Module,
        loss_weight: float = 1.0,
        ignore_value: int = -1,
        # extra parameters
        transformer_predictor: nn.Module,
        transformer_in_feature: str,
        temporal_enabled: bool = False,
        temporal_num_memory_queries: int = 5,
        temporal_memory_topk: int = 5,
        temporal_memory_score_thresh: float = 0.3,
        temporal_memory_feature_source: str = "multi_scale_0",
        temporal_detach_memory_update: bool = True,
        temporal_enhance_levels: int = 3,
        temporal_refine_class: bool = False,
        temporal_refine_weight: float = 0.1,
        temporal_match_iou_thresh: float = 0.5,
        temporal_refine_score_thresh: float = 0.7,
        temporal_refine_gate_init: float = -6.0,
        temporal_refine_delta_scale: float = 0.25,
        temporal_refine_score_temp: float = 10.0,
        hidden_dim: int = 256,
        nheads: int = 8,
    ):
        """
        NOTE: this interface is experimental.
        Args:
            input_shape: shapes (channels and stride) of the input features
            num_classes: number of classes to predict
            pixel_decoder: the pixel decoder module
            loss_weight: loss weight
            ignore_value: category id to be ignored during training.
            transformer_predictor: the transformer decoder that makes prediction
            transformer_in_feature: input feature name to the transformer_predictor
        """
        super().__init__()
        input_shape = sorted(input_shape.items(), key=lambda x: x[1].stride)
        self.in_features = [k for k, v in input_shape]
        feature_strides = [v.stride for k, v in input_shape]
        feature_channels = [v.channels for k, v in input_shape]

        self.ignore_value = ignore_value
        self.common_stride = 4
        self.loss_weight = loss_weight

        self.pixel_decoder = pixel_decoder
        self.predictor = transformer_predictor
        self.transformer_in_feature = transformer_in_feature

        self.num_classes = num_classes
        self.temporal_enabled = temporal_enabled
        self.temporal_memory_feature_source = temporal_memory_feature_source
        if temporal_enabled:
            self.temporal_memory = TemporalMemoryEnhancer(
                hidden_dim=hidden_dim,
                num_classes=num_classes,
                num_memory_queries=temporal_num_memory_queries,
                memory_topk=temporal_memory_topk,
                score_threshold=temporal_memory_score_thresh,
                nheads=nheads,
                enhance_levels=temporal_enhance_levels,
                detach_memory_update=temporal_detach_memory_update,
                refine_class=temporal_refine_class,
                refine_weight=temporal_refine_weight,
                match_iou_thresh=temporal_match_iou_thresh,
                refine_score_thresh=temporal_refine_score_thresh,
                refine_gate_init=temporal_refine_gate_init,
                refine_delta_scale=temporal_refine_delta_scale,
                refine_score_temp=temporal_refine_score_temp,
            )
        else:
            self.temporal_memory = None
        self._inference_memory = None
        self._inference_refine_state = None

    @classmethod
    def from_config(cls, cfg, input_shape: Dict[str, ShapeSpec]):
        # figure out in_channels to transformer predictor
        if cfg.MODEL.MASK_FORMER.TRANSFORMER_IN_FEATURE == "transformer_encoder":
            transformer_predictor_in_channels = cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM
        elif cfg.MODEL.MASK_FORMER.TRANSFORMER_IN_FEATURE == "pixel_embedding":
            transformer_predictor_in_channels = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM
        elif cfg.MODEL.MASK_FORMER.TRANSFORMER_IN_FEATURE == "multi_scale_pixel_decoder":  # for maskformer2
            transformer_predictor_in_channels = cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM
        else:
            transformer_predictor_in_channels = input_shape[cfg.MODEL.MASK_FORMER.TRANSFORMER_IN_FEATURE].channels

        return {
            "input_shape": {
                k: v for k, v in input_shape.items() if k in cfg.MODEL.SEM_SEG_HEAD.IN_FEATURES
            },
            "ignore_value": cfg.MODEL.SEM_SEG_HEAD.IGNORE_VALUE,
            "num_classes": cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES,
            "pixel_decoder": build_pixel_decoder(cfg, input_shape),
            "loss_weight": cfg.MODEL.SEM_SEG_HEAD.LOSS_WEIGHT,
            "transformer_in_feature": cfg.MODEL.MASK_FORMER.TRANSFORMER_IN_FEATURE,
            "transformer_predictor": build_transformer_decoder(
                cfg,
                transformer_predictor_in_channels,
                mask_classification=True,
            ),
            "temporal_enabled": cfg.MODEL.MASK_FORMER.TEMPORAL.ENABLED,
            "temporal_num_memory_queries": cfg.MODEL.MASK_FORMER.TEMPORAL.NUM_MEMORY_QUERIES,
            "temporal_memory_topk": cfg.MODEL.MASK_FORMER.TEMPORAL.MEMORY_TOPK,
            "temporal_memory_score_thresh": cfg.MODEL.MASK_FORMER.TEMPORAL.MEMORY_SCORE_THRESH,
            "temporal_memory_feature_source": cfg.MODEL.MASK_FORMER.TEMPORAL.MEMORY_FEATURE_SOURCE,
            "temporal_detach_memory_update": cfg.MODEL.MASK_FORMER.TEMPORAL.DETACH_MEMORY_UPDATE,
            "temporal_enhance_levels": cfg.MODEL.MASK_FORMER.TEMPORAL.ENHANCE_LEVELS,
            "temporal_refine_class": cfg.MODEL.MASK_FORMER.TEMPORAL.REFINE_CLASS,
            "temporal_refine_weight": cfg.MODEL.MASK_FORMER.TEMPORAL.REFINE_WEIGHT,
            "temporal_match_iou_thresh": cfg.MODEL.MASK_FORMER.TEMPORAL.MATCH_IOU_THRESH,
            "temporal_refine_score_thresh": cfg.MODEL.MASK_FORMER.TEMPORAL.REFINE_SCORE_THRESH,
            "temporal_refine_gate_init": cfg.MODEL.MASK_FORMER.TEMPORAL.REFINE_GATE_INIT,
            "temporal_refine_delta_scale": cfg.MODEL.MASK_FORMER.TEMPORAL.REFINE_DELTA_SCALE,
            "temporal_refine_score_temp": cfg.MODEL.MASK_FORMER.TEMPORAL.REFINE_SCORE_TEMP,
            "hidden_dim": cfg.MODEL.MASK_FORMER.HIDDEN_DIM,
            "nheads": cfg.MODEL.MASK_FORMER.NHEADS,
        }

    def reset_temporal_memory(self):
        self._inference_memory = None
        self._inference_refine_state = None

    def forward(self, features, mask=None, temporal_shape=None, use_temporal=False):
        if self.temporal_enabled and temporal_shape is not None:
            return self.layers_temporal_clip(features, temporal_shape, mask)
        if self.temporal_enabled and use_temporal:
            predictions, self._inference_memory, self._inference_refine_state = self.layers_temporal_step(
                features, self._inference_memory, self._inference_refine_state, mask
            )
            return predictions
        return self.layers(features, mask)

    def layers(self, features, mask=None):
        mask_features, transformer_encoder_features, multi_scale_features = self.pixel_decoder.forward_features(features)
        if self.transformer_in_feature == "multi_scale_pixel_decoder":
            predictions = self.predictor(multi_scale_features, mask_features, mask)
        else:
            if self.transformer_in_feature == "transformer_encoder":
                assert (
                    transformer_encoder_features is not None
                ), "Please use the TransformerEncoderPixelDecoder."
                predictions = self.predictor(transformer_encoder_features, mask_features, mask)
            elif self.transformer_in_feature == "pixel_embedding":
                predictions = self.predictor(mask_features, mask_features, mask)
            else:
                predictions = self.predictor(features[self.transformer_in_feature], mask_features, mask)
        return predictions

    def temporal_memory_reference_feature(self, mask_features, multi_scale_features):
        source = self.temporal_memory_feature_source
        if source == "mask_features":
            return mask_features
        if source == "multi_scale_0":
            return multi_scale_features[0]
        if source == "multi_scale_last":
            return multi_scale_features[-1]
        raise ValueError(f"Unsupported temporal memory feature source: {source}")


# Temporal extension methods are attached below to keep the original single-frame path untouched.
def _mask_former_head_layers_temporal_step(self, features, memory=None, refine_state=None, mask=None):
    mask_features, transformer_encoder_features, multi_scale_features = self.pixel_decoder.forward_features(features)
    if self.transformer_in_feature != "multi_scale_pixel_decoder":
        raise NotImplementedError("Temporal memory currently supports multi_scale_pixel_decoder only.")

    batch_size = multi_scale_features[0].shape[0]
    if memory is None or memory.shape[0] != batch_size:
        memory = self.temporal_memory.init_memory(
            batch_size,
            device=multi_scale_features[0].device,
            dtype=multi_scale_features[0].dtype,
        )
    enhanced_features = self.temporal_memory.enhance_features(multi_scale_features, memory)
    predictions = self.predictor(enhanced_features, mask_features, mask)
    predictions, refine_state = self.temporal_memory.refine_predictions(
        multi_scale_features[0], predictions, refine_state
    )
    memory_reference_feature = self.temporal_memory_reference_feature(mask_features, multi_scale_features)
    instance_tokens = self.temporal_memory.encode_instances(memory_reference_feature, predictions)
    memory = self.temporal_memory.update_memory(memory, instance_tokens)
    return predictions, memory, refine_state


def _mask_former_head_layers_temporal_clip(self, features, temporal_shape, mask=None):
    batch_size, clip_len = temporal_shape
    mask_features, transformer_encoder_features, multi_scale_features = self.pixel_decoder.forward_features(features)
    if self.transformer_in_feature != "multi_scale_pixel_decoder":
        raise NotImplementedError("Temporal memory currently supports multi_scale_pixel_decoder only.")

    memory = self.temporal_memory.init_memory(
        batch_size,
        device=multi_scale_features[0].device,
        dtype=multi_scale_features[0].dtype,
    )
    predictions_per_frame = []
    refine_state = None
    reshaped_features = [
        feature.view(batch_size, clip_len, *feature.shape[1:]) for feature in multi_scale_features
    ]
    reshaped_mask_features = mask_features.view(batch_size, clip_len, *mask_features.shape[1:])
    for frame_index in range(clip_len):
        frame_features = [feature[:, frame_index].contiguous() for feature in reshaped_features]
        frame_mask_features = reshaped_mask_features[:, frame_index].contiguous()
        enhanced_features = self.temporal_memory.enhance_features(frame_features, memory)
        predictions = self.predictor(enhanced_features, frame_mask_features, mask)
        predictions, refine_state = self.temporal_memory.refine_predictions(
            frame_features[0], predictions, refine_state
        )
        memory_reference_feature = self.temporal_memory_reference_feature(frame_mask_features, frame_features)
        instance_tokens = self.temporal_memory.encode_instances(memory_reference_feature, predictions)
        memory = self.temporal_memory.update_memory(memory, instance_tokens)
        predictions_per_frame.append(predictions)
    return _mask_former_head_merge_temporal_predictions(predictions_per_frame)


def _mask_former_head_merge_temporal_predictions(predictions_per_frame):
    merged = {
        "pred_logits": torch.cat([item["pred_logits"] for item in predictions_per_frame], dim=0),
        "pred_masks": torch.cat([item["pred_masks"] for item in predictions_per_frame], dim=0),
    }
    if "pred_changes" in predictions_per_frame[0]:
        merged["pred_changes"] = torch.cat([item["pred_changes"] for item in predictions_per_frame], dim=0)
    if "pred_queries" in predictions_per_frame[0]:
        merged["pred_queries"] = torch.cat([item["pred_queries"] for item in predictions_per_frame], dim=0)
    if "aux_outputs" in predictions_per_frame[0]:
        merged_aux = []
        for aux_index in range(len(predictions_per_frame[0]["aux_outputs"])):
            merged_aux.append(
                {
                    "pred_logits": torch.cat(
                        [item["aux_outputs"][aux_index]["pred_logits"] for item in predictions_per_frame],
                        dim=0,
                    ),
                    "pred_masks": torch.cat(
                        [item["aux_outputs"][aux_index]["pred_masks"] for item in predictions_per_frame],
                        dim=0,
                    ),
                    "pred_changes": torch.cat(
                        [item["aux_outputs"][aux_index]["pred_changes"] for item in predictions_per_frame],
                        dim=0,
                    ),
                }
            )
        merged["aux_outputs"] = merged_aux
    return merged


MaskFormerHead.layers_temporal_step = _mask_former_head_layers_temporal_step
MaskFormerHead.layers_temporal_clip = _mask_former_head_layers_temporal_clip
