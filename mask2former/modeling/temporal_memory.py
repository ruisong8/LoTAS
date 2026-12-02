# Copyright (c) Facebook, Inc. and its affiliates.
import torch
from torch import nn
from torch.nn import functional as F


class TemporalMemoryEnhancer(nn.Module):
    """Enhance pixel-decoder features with a small per-video memory bank."""

    def __init__(
        self,
        *,
        hidden_dim,
        num_classes,
        num_memory_queries=5,
        memory_topk=5,
        score_threshold=0.3,
        nheads=8,
        enhance_levels=3,
        detach_memory_update=True,
        refine_class=False,
        refine_weight=1.0,
        match_iou_thresh=0.3,
        refine_score_thresh=0.5,
        refine_gate_init=-4.0,
        refine_delta_scale=1.0,
        refine_score_temp=10.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_memory_queries = num_memory_queries
        self.memory_topk = memory_topk
        self.score_threshold = score_threshold
        self.enhance_levels = enhance_levels
        self.detach_memory_update = detach_memory_update
        self.refine_class = refine_class
        self.refine_weight = refine_weight
        self.match_iou_thresh = match_iou_thresh
        self.refine_score_thresh = refine_score_thresh
        self.refine_gate_init = refine_gate_init
        self.refine_delta_scale = refine_delta_scale
        self.refine_score_temp = refine_score_temp

        self.initial_memory = nn.Parameter(torch.randn(num_memory_queries, hidden_dim) * 0.02)
        self.feature_memory_attn = nn.ModuleList(
            [nn.MultiheadAttention(hidden_dim, nheads, dropout=0.0) for _ in range(enhance_levels)]
        )
        self.feature_memory_ffn = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(enhance_levels)
            ]
        )
        self.instance_encoder = nn.Sequential(
            nn.Linear(hidden_dim + num_classes + 1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.memory_update_attn = nn.MultiheadAttention(hidden_dim, nheads, dropout=0.0)
        self.memory_update_ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        if self.refine_class:
            refine_input_dim = hidden_dim + (num_classes + 1) + (num_classes + 1) + 6 + 1
            self.class_refiner = nn.Sequential(
                nn.Linear(refine_input_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, num_classes + 1),
            )
            self.refine_gate = nn.Sequential(
                nn.Linear(refine_input_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, 1),
            )
            nn.init.zeros_(self.class_refiner[-1].weight)
            nn.init.zeros_(self.class_refiner[-1].bias)
            nn.init.zeros_(self.refine_gate[-1].weight)
            nn.init.constant_(self.refine_gate[-1].bias, refine_gate_init)
        else:
            self.class_refiner = None
            self.refine_gate = None

    def init_memory(self, batch_size, device=None, dtype=None):
        memory = self.initial_memory
        if device is not None or dtype is not None:
            memory = memory.to(device=device, dtype=dtype)
        return memory.unsqueeze(0).repeat(batch_size, 1, 1)

    def enhance_features(self, multi_scale_features, memory):
        enhanced = list(multi_scale_features)
        levels = min(self.enhance_levels, len(enhanced))
        memory_seq = memory.transpose(0, 1)
        for level in range(levels):
            feature = enhanced[level]
            b, c, h, w = feature.shape
            feature_seq = feature.flatten(2).permute(2, 0, 1)
            attn_out, _ = self.feature_memory_attn[level](feature_seq, memory_seq, memory_seq)
            attn_out = self.feature_memory_ffn[level](attn_out)
            enhanced[level] = feature + attn_out.permute(1, 2, 0).reshape(b, c, h, w)
        return enhanced

    def encode_instances(self, reference_feature, predictions):
        pred_logits = predictions["pred_logits"]
        pred_masks = predictions["pred_masks"]
        b, q, _ = pred_logits.shape
        probs = F.softmax(pred_logits, dim=-1)
        foreground_probs = probs[..., : self.num_classes]
        class_scores, _ = foreground_probs.max(dim=-1)

        masks = pred_masks.sigmoid()
        resized_masks = F.interpolate(
            masks,
            size=reference_feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        mask_quality = resized_masks.flatten(2).mean(dim=-1)
        ranking_scores = class_scores * mask_quality
        topk = min(self.memory_topk, q)
        topk_indices = ranking_scores.topk(topk, dim=1).indices

        gather_masks = topk_indices[:, :, None, None].expand(
            b, topk, resized_masks.shape[-2], resized_masks.shape[-1]
        )
        topk_masks = resized_masks.gather(1, gather_masks)
        denom = topk_masks.flatten(2).sum(dim=-1).clamp_min(1e-6)
        pooled = torch.einsum("bkhw,bchw->bkc", topk_masks, reference_feature) / denom.unsqueeze(-1)

        gather_classes = topk_indices[:, :, None].expand(b, topk, self.num_classes)
        topk_class_dist = foreground_probs.gather(1, gather_classes)
        topk_scores = ranking_scores.gather(1, topk_indices).unsqueeze(-1)
        tokens = self.instance_encoder(torch.cat([pooled, topk_class_dist, topk_scores], dim=-1))
        valid = (topk_scores >= self.score_threshold).to(tokens.dtype)
        tokens = tokens * valid

        if topk < self.num_memory_queries:
            pad = tokens.new_zeros(b, self.num_memory_queries - topk, self.hidden_dim)
            tokens = torch.cat([tokens, pad], dim=1)
        return tokens[:, : self.num_memory_queries]

    def update_memory(self, memory, instance_tokens):
        if self.detach_memory_update:
            memory = memory.detach()
        query = memory.transpose(0, 1)
        key_value = instance_tokens.transpose(0, 1)
        update, _ = self.memory_update_attn(query, key_value, key_value)
        update = self.memory_update_ffn(update)
        return memory + update.transpose(0, 1)


    def refine_predictions(self, reference_feature, predictions, prev_state=None):
        if not self.refine_class or self.class_refiner is None or self.refine_gate is None:
            return predictions, None
        if "pred_queries" not in predictions:
            return predictions, self.build_frame_state(predictions)

        logits = predictions["pred_logits"]
        masks = predictions["pred_masks"]
        queries = predictions["pred_queries"]
        class_prob = F.softmax(logits, dim=-1)
        foreground_prob = class_prob[..., : self.num_classes]
        current_class_score = foreground_prob.max(dim=-1).values
        current_area = self.normalized_mask_area(masks).unsqueeze(-1)

        prev_class_prob, motion_features, matched_prev_score = self.match_previous_frame(
            masks, queries, prev_state
        )
        context = torch.cat(
            [queries, class_prob, prev_class_prob, motion_features, current_area], dim=-1
        )
        delta_logits = torch.tanh(self.class_refiner(context)) * self.refine_delta_scale
        delta_logits = delta_logits.clone()
        delta_logits[..., self.num_classes] = 0.0
        gate = torch.sigmoid(self.refine_gate(context))
        matched = (motion_features[..., 5] < 0.5).unsqueeze(-1).to(delta_logits.dtype)
        current_score_gate = torch.sigmoid(
            (current_class_score - self.refine_score_thresh) * self.refine_score_temp
        )
        prev_score_gate = torch.sigmoid(
            (matched_prev_score - self.refine_score_thresh) * self.refine_score_temp
        )
        score_gate = (current_score_gate * prev_score_gate).unsqueeze(-1)
        predictions = dict(predictions)
        predictions["pred_logits"] = logits + self.refine_weight * matched * score_gate * gate * delta_logits
        return predictions, self.build_frame_state(predictions)

    def build_frame_state(self, predictions):
        state = {
            "pred_logits": predictions["pred_logits"].detach(),
            "pred_masks": predictions["pred_masks"].detach(),
        }
        if "pred_queries" in predictions:
            state["pred_queries"] = predictions["pred_queries"].detach()
        state["class_prob"] = F.softmax(state["pred_logits"], dim=-1)
        return state

    def mask_pool(self, reference_feature, pred_masks):
        masks = pred_masks.sigmoid()
        resized_masks = F.interpolate(
            masks,
            size=reference_feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        denom = resized_masks.flatten(2).sum(dim=-1).clamp_min(1e-6)
        return torch.einsum("bqhw,bchw->bqc", resized_masks, reference_feature) / denom.unsqueeze(-1)

    def match_previous_frame(self, current_masks, current_queries, prev_state):
        b, q, h, w = current_masks.shape
        device = current_masks.device
        dtype = current_masks.dtype
        zero_prev_prob = current_masks.new_zeros(b, q, self.num_classes + 1)
        zero_prev_score = current_masks.new_zeros(b, q)
        motion = current_masks.new_zeros(b, q, 6)
        motion[..., 5] = 1.0
        if prev_state is None or "pred_masks" not in prev_state or "pred_queries" not in prev_state:
            return zero_prev_prob, motion, zero_prev_score

        prev_masks = prev_state["pred_masks"].to(device=device, dtype=dtype)
        prev_queries = prev_state["pred_queries"].to(device=device, dtype=current_queries.dtype)
        prev_class_prob = prev_state["class_prob"].to(device=device, dtype=current_queries.dtype)
        if prev_masks.shape[-2:] != current_masks.shape[-2:]:
            prev_masks = F.interpolate(prev_masks, size=(h, w), mode="bilinear", align_corners=False)

        current_binary = (current_masks.sigmoid() > 0.5).flatten(2).float()
        prev_binary = (prev_masks.sigmoid() > 0.5).flatten(2).float()
        intersection = torch.bmm(current_binary, prev_binary.transpose(1, 2))
        current_area = current_binary.sum(dim=-1)
        prev_area = prev_binary.sum(dim=-1)
        union = current_area.unsqueeze(-1) + prev_area.unsqueeze(1) - intersection
        pair_iou = intersection / union.clamp_min(1e-6)
        best_iou, best_indices = pair_iou.max(dim=-1)
        matched = best_iou >= self.match_iou_thresh

        gather_prob = best_indices.unsqueeze(-1).expand(b, q, self.num_classes + 1)
        matched_prev_prob = prev_class_prob.gather(1, gather_prob)
        matched_prev_prob = matched_prev_prob * matched.unsqueeze(-1).to(matched_prev_prob.dtype)
        matched_prev_score = matched_prev_prob[..., : self.num_classes].max(dim=-1).values

        current_center_x, current_center_y = self.mask_centers(current_binary, h, w)
        prev_center_x, prev_center_y = self.mask_centers(prev_binary, h, w)
        matched_prev_cx = prev_center_x.gather(1, best_indices)
        matched_prev_cy = prev_center_y.gather(1, best_indices)
        matched_prev_area = prev_area.gather(1, best_indices)

        dx = (current_center_x - matched_prev_cx) / max(float(w), 1.0)
        dy = (current_center_y - matched_prev_cy) / max(float(h), 1.0)
        area_ratio = torch.log((current_area + 1.0) / (matched_prev_area + 1.0))

        matched_prev_queries = prev_queries.gather(
            1, best_indices.unsqueeze(-1).expand(b, q, current_queries.shape[-1])
        )
        cosine = F.cosine_similarity(current_queries, matched_prev_queries, dim=-1)

        motion = torch.stack(
            [best_iou, dx, dy, area_ratio, cosine, (~matched).to(dtype)], dim=-1
        )
        motion = motion * matched.unsqueeze(-1).to(dtype)
        motion[..., 5] = (~matched).to(dtype)
        return matched_prev_prob, motion, matched_prev_score

    @staticmethod
    def normalized_mask_area(pred_masks):
        binary = (pred_masks.sigmoid() > 0.5).flatten(2).float()
        return binary.mean(dim=-1)

    @staticmethod
    def mask_centers(flat_masks, height, width):
        b, q, _ = flat_masks.shape
        ys = torch.arange(height, device=flat_masks.device, dtype=flat_masks.dtype)
        xs = torch.arange(width, device=flat_masks.device, dtype=flat_masks.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        xx = xx.reshape(1, 1, -1)
        yy = yy.reshape(1, 1, -1)
        area = flat_masks.sum(dim=-1).clamp_min(1.0)
        center_x = (flat_masks * xx).sum(dim=-1) / area
        center_y = (flat_masks * yy).sum(dim=-1) / area
        return center_x, center_y
