#!/usr/bin/env python
import argparse
import math
import os
import re
from collections import defaultdict

import numpy as np

from eval_davsor_sor import (
    SA_SOR,
    SPLIT_DIRS,
    Siris_SOR,
    gt_path_for_pred,
    iter_pred_paths,
    load_rank_map,
)


def frame_sort_key(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    match = re.search(r"(\d+)$", stem)
    return (int(match.group(1)), stem) if match else (math.inf, stem)


def split_video_paths(pred_root):
    videos = defaultdict(list)
    for pred_path in iter_pred_paths(pred_root):
        video_name = os.path.relpath(pred_path, pred_root).split(os.sep, 1)[0]
        videos[video_name].append(pred_path)

    halves = {"first_50": set(), "second_50": set()}
    for paths in videos.values():
        paths.sort(key=frame_sort_key)
        split_index = (len(paths) + 1) // 2
        halves["first_50"].update(paths[:split_index])
        halves["second_50"].update(paths[split_index:])
    return videos, halves


def empty_metrics():
    return {"sa_sor": 0.0, "sor": 0.0, "mae": 0.0, "valid": 0, "missing_gt": 0}


def calculate_metrics(gt_mask, pred_mask, threshold):
    sa_sor = SA_SOR(gt_mask, pred_mask, threshold=threshold)[0]
    sor = Siris_SOR(gt_mask, pred_mask, threshold=threshold)[0]
    mae = np.mean(
        np.abs(pred_mask.astype(float) - gt_mask.astype(float))
    ) / 255.0
    return (
        0.0 if math.isnan(sa_sor) else sa_sor,
        0.0 if sor is None else sor,
        mae,
    )


def update_metrics(metrics, values):
    sa_sor, sor, mae = values
    metrics["sa_sor"] += sa_sor
    metrics["sor"] += sor
    metrics["mae"] += mae
    metrics["valid"] += 1


def print_metrics(name, metrics):
    valid = metrics["valid"]
    if valid == 0:
        print(f"[{name}] No valid prediction/GT pairs")
        return
    avg_sor = metrics["sor"] / valid
    avg_sa_sor = metrics["sa_sor"] / valid
    print(f"[{name}]")
    print(f"Valid images: {valid}")
    print(f"Missing GT: {metrics['missing_gt']}")
    print(f"Avg SOR: {avg_sor}")
    print(f"Avg Norm. SOR: {(1.0 + avg_sor) / 2.0}")
    print(f"Avg SA-SOR: {avg_sa_sor}")
    print(f"Avg Norm. SA-SOR: {(1.0 + avg_sa_sor) / 2.0}")
    print(f"Avg MAE: {metrics['mae'] / valid}")


def parse_args():
    parser = argparse.ArgumentParser(
        "Evaluate DAVSOR rank maps on the first and second half of every video."
    )
    parser.add_argument("--pred-root", required=True)
    parser.add_argument("--davsor-root", default=os.getenv("DAVSOR_ROOT", "davsor"))
    parser.add_argument("--split", choices=sorted(SPLIT_DIRS), default="test")
    parser.add_argument("--gt-root", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    pred_root = args.pred_root
    gt_root = args.gt_root or os.path.join(args.davsor_root, SPLIT_DIRS[args.split])
    videos, halves = split_video_paths(pred_root)
    metrics = {
        "overall": empty_metrics(),
        "first_50": empty_metrics(),
        "second_50": empty_metrics(),
    }

    for pred_path in iter_pred_paths(pred_root):
        half_name = "first_50" if pred_path in halves["first_50"] else "second_50"
        gt_path = gt_path_for_pred(pred_path, pred_root, gt_root)
        if not os.path.exists(gt_path):
            metrics["overall"]["missing_gt"] += 1
            metrics[half_name]["missing_gt"] += 1
            continue

        gt_mask = load_rank_map(gt_path)
        pred_mask = load_rank_map(pred_path)
        if pred_mask.shape != gt_mask.shape:
            raise ValueError(
                f"Shape mismatch: pred={pred_mask.shape}, gt={gt_mask.shape}, "
                f"path={pred_path}"
            )
        values = calculate_metrics(gt_mask, pred_mask, args.threshold)
        update_metrics(metrics["overall"], values)
        update_metrics(metrics[half_name], values)

    print(f"Videos: {len(videos)}")
    print_metrics("overall", metrics["overall"])
    print_metrics("first_50", metrics["first_50"])
    print_metrics("second_50", metrics["second_50"])


if __name__ == "__main__":
    main()
