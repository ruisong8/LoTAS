# Copyright (c) Facebook, Inc. and its affiliates.
import logging
import math
import os
from collections import OrderedDict
from queue import PriorityQueue

import numpy as np
import torch
from PIL import Image
from scipy import stats

import detectron2.utils.comm as comm
from detectron2.evaluation import DatasetEvaluator


class DAVSORInstanceSOREvaluator(DatasetEvaluator):
    """Evaluate DAVSOR instance predictions with rank-map SOR metrics."""

    CLASS_TO_RANK_VALUE = np.asarray([255, 127, 85, 63, 51, 42, 36, 31], dtype=np.uint8)

    def __init__(
        self,
        dataset_name,
        distributed=True,
        output_dir=None,
        score_threshold=0.5,
        min_area=16,
        threshold=0.5,
    ):
        self._logger = logging.getLogger(__name__)
        self._dataset_name = dataset_name
        self._distributed = distributed
        self._output_dir = output_dir
        self._rank_pred_dir = os.path.join(output_dir, "rank_pred") if output_dir else None
        self._score_threshold = score_threshold
        self._min_area = min_area
        self._threshold = threshold
        self._cpu_device = torch.device("cpu")
        self.reset()

    def reset(self):
        self._total_sa_sor = 0.0
        self._total_sor = 0.0
        self._total_mae = 0.0
        self._valid_imgs = 0
        self._missing_gt = 0

    def process(self, inputs, outputs):
        if self._rank_pred_dir is not None:
            os.makedirs(self._rank_pred_dir, exist_ok=True)

        for input_per_image, output_per_image in zip(inputs, outputs):
            rank_pred = self._rank_prediction(output_per_image["instances"].to(self._cpu_device))
            gt_path = self._gt_path(input_per_image)
            if not os.path.exists(gt_path):
                self._missing_gt += 1
                continue

            gt_mask = np.asarray(Image.open(gt_path).convert("L"), dtype=np.uint8)
            if rank_pred.shape != gt_mask.shape:
                raise AssertionError(
                    f"Mask and gt size should match: pred={rank_pred.shape}, "
                    f"gt={gt_mask.shape}, path={input_per_image['file_name']}"
                )

            if self._rank_pred_dir is not None:
                video_name, frame_name = self._video_and_frame_name(input_per_image)
                save_path = os.path.join(self._rank_pred_dir, video_name, frame_name)
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                Image.fromarray(rank_pred, mode="L").save(save_path)

            sa_sor = self._sa_sor(gt_mask, rank_pred, threshold=self._threshold)[0]
            sor = self._sor(gt_mask, rank_pred, threshold=self._threshold)[0]
            if math.isnan(sa_sor):
                sa_sor = 0.0
            if sor is None:
                sor = 0.0
            mae = np.mean(np.abs(rank_pred.astype(float) - gt_mask.astype(float))) / 255

            self._valid_imgs += 1
            self._total_sa_sor += sa_sor
            self._total_sor += sor
            self._total_mae += mae

    def evaluate(self):
        totals = np.asarray(
            [
                self._total_sa_sor,
                self._total_sor,
                self._total_mae,
                self._valid_imgs,
                self._missing_gt,
            ],
            dtype=np.float64,
        )
        if self._distributed:
            comm.synchronize()
            gathered = comm.gather(totals, dst=0)
            if not comm.is_main_process():
                return {}
            totals = np.sum(gathered, axis=0)

        total_sa_sor, total_sor, total_mae, valid_imgs, missing_gt = totals
        valid_imgs = int(valid_imgs)
        missing_gt = int(missing_gt)
        if valid_imgs == 0:
            raise RuntimeError("No valid DAVSOR prediction/GT pairs were evaluated.")

        avg_sor = float(total_sor / valid_imgs)
        avg_sa_sor = float(total_sa_sor / valid_imgs)
        avg_mae = float(total_mae / valid_imgs)
        results = OrderedDict(
            {
                "davsor_sor": {
                    "SOR": avg_sor,
                    "Norm-SOR": (1.0 + avg_sor) / 2.0,
                    "SA-SOR": avg_sa_sor,
                    "Norm-SA-SOR": (1.0 + avg_sa_sor) / 2.0,
                    "MAE": avg_mae,
                    "valid_images": valid_imgs,
                    "missing_gt": missing_gt,
                }
            }
        )
        self._logger.info(results)
        return results

    def _rank_prediction(self, instances):
        shape = tuple(instances.image_size)
        output = np.zeros(shape, dtype=np.uint8)
        if len(instances) == 0:
            return output

        masks = instances.pred_masks.detach().cpu().numpy().astype(bool)
        classes = instances.pred_classes.detach().cpu().numpy().astype(int)
        scores = instances.scores.detach().cpu().numpy().astype(float)
        if instances.has("saliency_scores"):
            saliency_scores = instances.saliency_scores.detach().cpu().numpy().astype(float)
        else:
            saliency_scores = (len(self.CLASS_TO_RANK_VALUE) - classes).astype(float)

        kept = []
        for index, (mask, cls, score, saliency_score) in enumerate(
            zip(masks, classes, scores, saliency_scores)
        ):
            area = int(mask.sum())
            if cls < 0 or cls >= len(self.CLASS_TO_RANK_VALUE):
                continue
            if score < self._score_threshold or area < self._min_area:
                continue
            kept.append(
                {
                    "index": index,
                    "mask": mask,
                    "score": score,
                    "saliency_score": saliency_score,
                    "area": area,
                }
            )

        sorted_instances = sorted(
            kept, key=lambda item: (-item["saliency_score"], -item["score"], -item["area"])
        )
        rank_values = [255, 127, 85, 63, 51, 42, 36, 31, 27, 24, 21, 18, 15, 12, 9, 6, 3]
        rank_by_index = {}
        for order, instance in enumerate(sorted_instances):
            if order < len(rank_values):
                rank_value = rank_values[order]
            else:
                rank_value = max(1, rank_values[-1] - 3 * (order - len(rank_values) + 1))
            rank_by_index[instance["index"]] = rank_value

        for instance in sorted(kept, key=lambda item: item["score"]):
            output[instance["mask"]] = rank_by_index[instance["index"]]
        return output

    def _gt_path(self, input_per_image):
        image_path = input_per_image["file_name"]
        video_dir = os.path.dirname(os.path.dirname(image_path))
        return os.path.join(video_dir, "rank_smooth", os.path.basename(image_path))

    def _video_and_frame_name(self, input_per_image):
        image_path = input_per_image["file_name"]
        return os.path.basename(os.path.dirname(os.path.dirname(image_path))), os.path.basename(image_path)

    @staticmethod
    def _sa_sor(gt, pred, threshold=0.5):
        gset = np.unique(np.append(np.unique(gt), 0))
        pset = np.unique(np.append(np.unique(pred), 0))

        def iou(x, y):
            intersection = np.logical_and(x, y).sum()
            union = np.logical_or(x, y).sum()
            return intersection / union

        pq = PriorityQueue()
        for ge in gset:
            if ge == 0:
                continue
            for pe in pset:
                if pe == 0:
                    continue
                pq.put((1.0 - iou(gt == ge, pred == pe), ge, pe))

        gas = np.argsort(gset)
        g2rank = {}
        grank = {}
        pas = np.argsort(pset)
        p2rank = {}
        prank = {}
        for r in range(len(gset)):
            g2rank[gset[gas[r]]] = r
            grank[r] = None
        grank[0] = 0
        for r in range(len(pset)):
            p2rank[pset[pas[r]]] = r
            prank[r] = None
        prank[0] = 0

        while not pq.empty():
            riou, ge, pe = pq.get()
            riou = 1.0 - riou
            if riou < threshold:
                break
            gr = g2rank[ge]
            pr = p2rank[pe]
            if grank[gr] is None and prank[pr] is None:
                grank[gr] = pr
                prank[pr] = gr
            elif grank[gr] is None:
                grank[gr] = 0
            if None not in grank.values():
                break

        gt_rank = []
        pred_rank = []
        for r in grank:
            if r > 0:
                gt_rank.append(r)
                pred_rank.append(0 if grank[r] is None else grank[r])

        return DAVSORInstanceSOREvaluator._corr(
            np.array(gt_rank, dtype=float), np.array(pred_rank, dtype=float)
        ), gt_rank, pred_rank

    @staticmethod
    def _sor(gt, pred, threshold=0.5):
        gset = np.unique(np.append(np.unique(gt), 0))
        grak = np.argsort(np.argsort(gset))
        gmap = {gset[i]: grak[i] for i in range(len(gset))}
        pset = np.unique(np.append(np.unique(pred), 0))
        prak = np.argsort(np.argsort(pset))
        pmap = {pset[i]: prak[i] for i in range(len(pset))}

        gt_rank_map = np.empty_like(gt)
        for ge in gset:
            gt_rank_map[gt == ge] = gmap[ge]
        pred_rank_map = np.empty_like(pred)
        for pe in pset:
            pred_rank_map[pred == pe] = pmap[pe]

        gt_rank = []
        pred_rank = []
        for r in range(1, len(gset)):
            gtrank_r = gt_rank_map == r
            intersection = np.where(gtrank_r, pred_rank_map, 0)
            if (intersection > 0).sum() > threshold * gtrank_r.sum():
                vals = intersection[intersection > 0].ravel()
                pred_rank.append(stats.mode(vals, keepdims=True).mode.item())
            else:
                pred_rank.append(0)
            gt_rank.append(r)

        filtered_gt = []
        filtered_pred = []
        for g, p in zip(gt_rank, pred_rank):
            if g == 0 or p == 0:
                continue
            filtered_gt.append(g)
            filtered_pred.append(p)
        if len(filtered_gt) == 1:
            return 1, filtered_gt, filtered_pred
        if len(filtered_gt) > 1:
            return DAVSORInstanceSOREvaluator._corr(
                np.array(filtered_gt), np.array(filtered_pred)
            ), filtered_gt, filtered_pred
        return None, filtered_gt, filtered_pred

    @staticmethod
    def _corr(x, y):
        return ((x - x.mean()) * (y - y.mean())).mean() / (np.std(x) * np.std(y) + 1e-9)
