# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from https://github.com/facebookresearch/detr/blob/master/models/detr.py
"""
MaskFormer criterion.
"""
import logging

import torch
import torch.nn.functional as F
from torch import nn

from detectron2.utils.comm import get_world_size
from detectron2.projects.point_rend.point_features import (
    get_uncertain_point_coords_with_randomness,
    point_sample,
)

from ..utils.misc import is_dist_avail_and_initialized, nested_tensor_from_tensor_list


def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


dice_loss_jit = torch.jit.script(
    dice_loss
)  # type: torch.jit.ScriptModule


def sigmoid_ce_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

    return loss.mean(1).sum() / num_masks


sigmoid_ce_loss_jit = torch.jit.script(
    sigmoid_ce_loss
)  # type: torch.jit.ScriptModule


def calculate_uncertainty(logits):
    """
    We estimate uncerainty as L1 distance between 0.0 and the logit prediction in 'logits' for the
        foreground class in `classes`.
    Args:
        logits (Tensor): A tensor of shape (R, 1, ...) for class-specific or
            class-agnostic, where R is the total number of predicted masks in all images and C is
            the number of foreground classes. The values are logits.
    Returns:
        scores (Tensor): A tensor of shape (R, 1, ...) that contains uncertainty scores with
            the most uncertain locations having the highest uncertainty score.
    """
    assert logits.shape[1] == 1
    gt_class_logits = logits.clone()
    return -(torch.abs(gt_class_logits))


class SetCriterion(nn.Module):
    """This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """

    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses,
                 num_points, oversample_ratio, importance_sample_ratio,
                 ordinal_rank_scores=None, ordinal_rank_weights=None,
                 ordinal_loss_type="smooth_l1",
                 ordinal_deep_supervision=False,
                 ordinal_smooth_l1_beta=1.0,
                 ordinal_pairwise_rho=1.0,
                 change_deep_supervision=False):
        """Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

        if ordinal_rank_scores is None:
            ordinal_rank_scores = []
        if ordinal_rank_weights is None:
            ordinal_rank_weights = []
        if len(ordinal_rank_scores) == 0:
            ordinal_rank_scores = [0.0 for _ in range(self.num_classes)]
        if len(ordinal_rank_weights) == 0:
            ordinal_rank_weights = [1.0 for _ in range(self.num_classes)]
        if len(ordinal_rank_scores) != self.num_classes:
            raise ValueError(
                f"Expected {self.num_classes} ordinal rank scores, "
                f"got {len(ordinal_rank_scores)}."
            )
        if len(ordinal_rank_weights) != self.num_classes:
            raise ValueError(
                f"Expected {self.num_classes} ordinal rank weights, "
                f"got {len(ordinal_rank_weights)}."
            )
        self.register_buffer(
            "ordinal_rank_scores", torch.as_tensor(ordinal_rank_scores, dtype=torch.float)
        )
        self.register_buffer(
            "ordinal_rank_weights", torch.as_tensor(ordinal_rank_weights, dtype=torch.float)
        )
        self.ordinal_smooth_l1_beta = ordinal_smooth_l1_beta
        self.ordinal_loss_type = ordinal_loss_type
        self.ordinal_deep_supervision = ordinal_deep_supervision
        self.ordinal_pairwise_rho = ordinal_pairwise_rho
        self.change_deep_supervision = change_deep_supervision

        # pointwise mask loss parameters
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio

    def loss_labels(self, outputs, targets, indices, num_masks):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"].float()

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device
        )
        target_classes[idx] = target_classes_o

        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        losses = {"loss_ce": loss_ce}
        return losses
    
    def loss_ordinal(self, outputs, targets, indices, num_masks):
        """Ordinal rank loss for matched foreground queries."""
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"].float()
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])

        if target_classes_o.numel() == 0:
            return {"loss_ord": src_logits.sum() * 0.0}

        matched_logits = src_logits[idx]
        probs = matched_logits.softmax(dim=-1)[..., : self.num_classes]
        rank_scores = self.ordinal_rank_scores.to(probs.device)
        rank_weights = self.ordinal_rank_weights.to(probs.device)

        weights = rank_weights[target_classes_o]

        if self.ordinal_loss_type == "smooth_l1":
            pred_scores = (probs * rank_scores).sum(dim=-1)
            gt_scores = rank_scores[target_classes_o]
            loss_ord = F.smooth_l1_loss(
                pred_scores,
                gt_scores,
                beta=self.ordinal_smooth_l1_beta,
                reduction="none",
            )
        elif self.ordinal_loss_type == "cdf":
            target_dist = F.one_hot(target_classes_o, num_classes=self.num_classes).to(probs.dtype)
            pred_cdf = probs.cumsum(dim=-1)
            target_cdf = target_dist.cumsum(dim=-1)
            loss_ord = (pred_cdf - target_cdf).pow(2).mean(dim=-1)
        else:
            raise ValueError(f"Unsupported ordinal loss type: {self.ordinal_loss_type}")

        loss_ord = (loss_ord * weights).sum() / weights.sum().clamp(min=1e-6)
        return {"loss_ord": loss_ord}

    def loss_pairwise(self, outputs, targets, indices, num_masks):
        """RankNet-style pairwise loss for matched foreground queries."""
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"].float()
        rank_scores = self.ordinal_rank_scores.to(src_logits.device)

        image_losses = []
        for batch_idx, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() < 2:
                continue

            labels = targets[batch_idx]["labels"][tgt_idx]
            gt_scores = rank_scores[labels]
            pair_mask = gt_scores[:, None] > gt_scores[None, :]
            if not pair_mask.any():
                continue

            probs = src_logits[batch_idx, src_idx].softmax(dim=-1)[..., : self.num_classes]
            foreground_mass = probs.sum(dim=-1).clamp_min(1e-6)
            pred_scores = (probs * rank_scores).sum(dim=-1) / foreground_mass
            score_diff = pred_scores[:, None] - pred_scores[None, :]
            rank_gap = (gt_scores[:, None] - gt_scores[None, :]).abs()
            pair_weights = rank_gap.pow(self.ordinal_pairwise_rho)
            pair_losses = F.softplus(-score_diff)
            image_losses.append((pair_losses * pair_weights)[pair_mask].sum() / pair_mask.sum().float())

        if len(image_losses) == 0:
            return {"loss_pairwise": src_logits.sum() * 0.0}
        return {"loss_pairwise": torch.stack(image_losses).mean()}

    def loss_changes(self, outputs, targets, indices, num_masks):
        """Binary change loss for matched foreground queries. GT -1 is ignored."""
        assert "pred_changes" in outputs
        src_changes = outputs["pred_changes"].float()
        idx = self._get_src_permutation_idx(indices)
        target_changes = torch.cat([
            t.get("changes", torch.full_like(t["labels"], -1))[J]
            for t, (_, J) in zip(targets, indices)
        ])

        if target_changes.numel() == 0:
            return {"loss_change": src_changes.sum() * 0.0}
        valid = target_changes >= 0
        if not valid.any():
            return {"loss_change": src_changes.sum() * 0.0}

        matched_changes = src_changes[idx][valid]
        target_changes = target_changes[valid].to(dtype=torch.int64)
        return {"loss_change": F.cross_entropy(matched_changes, target_changes)}

    def loss_masks(self, outputs, targets, indices, num_masks):
        """Compute the losses related to the masks: the focal loss and the dice loss.
        targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_masks"]
        src_masks = src_masks[src_idx]
        masks = [t["masks"] for t in targets]
        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]

        # No need to upsample predictions as we are using normalized coordinates :)
        # N x 1 x H x W
        src_masks = src_masks[:, None]
        target_masks = target_masks[:, None]

        with torch.no_grad():
            # sample point_coords
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                lambda logits: calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
            ).squeeze(1)

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1)

        losses = {
            "loss_mask": sigmoid_ce_loss_jit(point_logits, point_labels, num_masks),
            "loss_dice": dice_loss_jit(point_logits, point_labels, num_masks),
        }

        del src_masks
        del target_masks
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_masks):
        loss_map = {
            'labels': self.loss_labels,
            'masks': self.loss_masks,
            'ordinal': self.loss_ordinal,
            'pairwise': self.loss_pairwise,
            'changes': self.loss_changes,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_masks)

    def forward(self, outputs, targets):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_masks = sum(len(t["labels"]) for t in targets)
        num_masks = torch.as_tensor(
            [num_masks], dtype=torch.float, device=next(iter(outputs.values())).device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_masks)
        num_masks = torch.clamp(num_masks / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss in ("ordinal", "pairwise") and not self.ordinal_deep_supervision:
                        continue
                    if loss == "changes" and not self.change_deep_supervision:
                        continue
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_masks)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses

    def __repr__(self):
        head = "Criterion " + self.__class__.__name__
        body = [
            "matcher: {}".format(self.matcher.__repr__(_repr_indent=8)),
            "losses: {}".format(self.losses),
            "weight_dict: {}".format(self.weight_dict),
            "num_classes: {}".format(self.num_classes),
            "eos_coef: {}".format(self.eos_coef),
            "num_points: {}".format(self.num_points),
            "oversample_ratio: {}".format(self.oversample_ratio),
            "importance_sample_ratio: {}".format(self.importance_sample_ratio),
            "ordinal_loss_type: {}".format(self.ordinal_loss_type),
            "ordinal_deep_supervision: {}".format(self.ordinal_deep_supervision),
            "ordinal_smooth_l1_beta: {}".format(self.ordinal_smooth_l1_beta),
            "ordinal_pairwise_rho: {}".format(self.ordinal_pairwise_rho),
            "change_deep_supervision: {}".format(self.change_deep_supervision),
        ]
        _repr_indent = 4
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)
