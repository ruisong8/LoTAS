#!/usr/bin/env python
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image

from eval_davsor_sor import SA_SOR, Siris_SOR


SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test"}


def parse_args():
    parser = argparse.ArgumentParser("Evaluate RVSOD saliency-ordering rank maps.")
    parser.add_argument("--pred-root", required=True)
    parser.add_argument("--rvsod-root", default="RVSOD")
    parser.add_argument("--split", choices=sorted(SPLIT_NAMES), default="test")
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    pred_root = Path(args.pred_root)
    gt_root = Path(args.rvsod_root) / SPLIT_NAMES[args.split] / "ranking saliency masks" / "img"
    totals = {"sa_sor": 0.0, "sor": 0.0, "mae": 0.0}
    valid = 0
    missing = 0
    for pred_path in sorted(pred_root.glob("*/*.png")):
        gt_path = gt_root / pred_path.relative_to(pred_root)
        if not gt_path.is_file():
            missing += 1
            continue
        pred = np.asarray(Image.open(pred_path).convert("L"), dtype=np.uint8)
        gt = np.asarray(Image.open(gt_path).convert("L"), dtype=np.uint8)
        if pred.shape != gt.shape:
            raise ValueError(f"Shape mismatch: pred={pred.shape}, gt={gt.shape}, path={pred_path}")
        sa_sor = SA_SOR(gt, pred, threshold=args.threshold)[0]
        sor = Siris_SOR(gt, pred, threshold=args.threshold)[0]
        totals["sa_sor"] += 0.0 if math.isnan(sa_sor) else sa_sor
        totals["sor"] += 0.0 if sor is None else sor
        totals["mae"] += np.mean(np.abs(pred.astype(float) - gt.astype(float))) / 255.0
        valid += 1
    if valid == 0:
        raise RuntimeError(f"No prediction/GT pairs found under {pred_root}")
    print(f"Valid images: {valid}")
    print(f"Missing GT: {missing}")
    print("Avg SOR:", totals["sor"] / valid)
    print("Avg Norm. SOR:", (1.0 + totals["sor"] / valid) / 2.0)
    print("Avg SA-SOR:", totals["sa_sor"] / valid)
    print("Avg Norm. SA-SOR:", (1.0 + totals["sa_sor"] / valid) / 2.0)
    print("Avg MAE:", totals["mae"] / valid)


if __name__ == "__main__":
    main()
