# Copyright (c) Facebook, Inc. and its affiliates.
import os

import numpy as np

from .davsor_instance_sor_evaluation import DAVSORInstanceSOREvaluator


class RVSODInstanceSOREvaluator(DAVSORInstanceSOREvaluator):
    """Evaluate RVSOD predictions against its ranking-saliency masks."""

    def evaluate(self):
        results = super().evaluate()
        if "davsor_sor" in results:
            results["rvsod_sor"] = results.pop("davsor_sor")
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
        num_instances = len(sorted_instances)
        rank_by_index = {}
        for order, instance in enumerate(sorted_instances):
            rank_value = int(round(255.0 * (num_instances - order) / num_instances))
            rank_by_index[instance["index"]] = max(1, min(255, rank_value))

        for instance in sorted(kept, key=lambda item: item["score"]):
            output[instance["mask"]] = rank_by_index[instance["index"]]
        return output

    def _gt_path(self, input_per_image):
        return input_per_image["rank_gt_file"]

    def _video_and_frame_name(self, input_per_image):
        return input_per_image["video_id"], os.path.basename(input_per_image["rank_gt_file"])
