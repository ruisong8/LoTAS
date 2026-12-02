import argparse
import math
import os
from glob import glob
from queue import PriorityQueue

import numpy as np
from PIL import Image
from scipy import stats


SPLIT_DIRS = {
    "train": "Training_Set",
    "val": "Validation_Set",
    "test": "Testing_Set",
}


def SA_SOR(GT, Predict, threshold=0.5):
    """Calculate SA-SOR on one rank map pair."""
    assert isinstance(GT, np.ndarray)
    assert isinstance(Predict, np.ndarray)
    assert GT.min() >= 0
    assert Predict.min() >= 0
    assert GT.shape == Predict.shape

    Gset = np.unique(np.append(np.unique(GT), 0))
    Pset = np.unique(np.append(np.unique(Predict), 0))

    intersection = lambda x, y: (np.logical_and(x, y)).sum()
    union = lambda x, y: (np.logical_or(x, y)).sum()
    iou = lambda x, y: intersection(x, y) / union(x, y)

    pq = PriorityQueue()
    for ge in Gset:
        if ge == 0:
            continue
        for pe in Pset:
            if pe == 0:
                continue
            pq.put((1.0 - iou(GT == ge, Predict == pe), ge, pe))

    Gas = np.argsort(Gset)
    G2rank = {}
    Grank = {}
    Pas = np.argsort(Pset)
    P2rank = {}
    Prank = {}

    for r in range(len(Gset)):
        G2rank[Gset[Gas[r]]] = r
        Grank[r] = None
    Grank[0] = 0

    for r in range(len(Pset)):
        P2rank[Pset[Pas[r]]] = r
        Prank[r] = None
    Prank[0] = 0

    while not pq.empty():
        riou, ge, pe = pq.get()
        riou = 1.0 - riou
        if riou < threshold:
            break

        gr = G2rank[ge]
        pr = P2rank[pe]
        if Grank[gr] is None and Prank[pr] is None:
            Grank[gr] = pr
            Prank[pr] = gr
        elif Grank[gr] is None:
            Grank[gr] = 0

        if None not in Grank.values():
            break

    gt_rank = []
    pt_rank = []
    for r in Grank:
        if r > 0:
            gt_rank.append(r)
            pt_rank.append(0 if Grank[r] is None else Grank[r])

    cov = lambda x, y: ((x - x.mean()) * (y - y.mean())).mean()
    coef = lambda x, y: cov(x, y) / (np.std(x) * np.std(y) + 1e-9)
    return coef(np.array(gt_rank, dtype=float), np.array(pt_rank, dtype=float)), gt_rank, pt_rank


def Siris_SOR(GT, Predict, threshold=0.5):
    """Calculate SOR on one rank map pair."""
    assert isinstance(GT, np.ndarray)
    assert isinstance(Predict, np.ndarray)
    assert GT.min() >= 0
    assert Predict.min() >= 0
    assert GT.shape == Predict.shape

    Gset = np.unique(np.append(np.unique(GT), 0))
    Grak = np.argsort(np.argsort(Gset))
    Gmap = {}
    for i in range(len(Gset)):
        Gmap[Gset[i]] = Grak[i]

    Pset = np.unique(np.append(np.unique(Predict), 0))
    Prak = np.argsort(np.argsort(Pset))
    Pmap = {}
    for i in range(len(Pset)):
        Pmap[Pset[i]] = Prak[i]

    GTrank = np.empty_like(GT)
    for ge in Gset:
        GTrank[GT == ge] = Gmap[ge]
    PTrank = np.empty_like(Predict)
    for pe in Pset:
        PTrank[Predict == pe] = Pmap[pe]

    gt_rank = []
    pred_rank = []
    for r in range(1, len(Gset)):
        gtrank_r = GTrank == r
        intersection = np.where(gtrank_r, PTrank, 0)
        if (intersection > 0).sum() > threshold * gtrank_r.sum():
            vals = intersection[intersection > 0].ravel()
            pred_rank.append(stats.mode(vals, keepdims=True).mode.item())
        else:
            pred_rank.append(0)
        gt_rank.append(r)

    new_gt_rank = []
    new_pred_rank = []
    for i in range(len(gt_rank)):
        if gt_rank[i] == 0 or pred_rank[i] == 0:
            continue
        new_gt_rank.append(gt_rank[i])
        new_pred_rank.append(pred_rank[i])
    gt_rank = new_gt_rank
    pred_rank = new_pred_rank

    cov = lambda x, y: ((x - x.mean()) * (y - y.mean())).mean()
    coef = lambda x, y: cov(x, y) / (np.std(x) * np.std(y) + 1e-9)
    sor = None
    if len(gt_rank) == 1:
        sor = 1
    elif len(gt_rank) > 1:
        sor = coef(np.array(gt_rank), np.array(pred_rank))

    return sor, gt_rank, pred_rank


def load_rank_map(path):
    return np.array(Image.open(path).convert("L"))


def iter_pred_paths(pred_root):
    pattern = os.path.join(pred_root, "*", "*.png")
    return sorted(glob(pattern))


def gt_path_for_pred(pred_path, pred_root, gt_root):
    rel_path = os.path.relpath(pred_path, pred_root)
    video_name, frame_name = rel_path.split(os.sep, 1)
    return os.path.join(gt_root, video_name, "rank_smooth", frame_name)


def parse_args():
    parser = argparse.ArgumentParser("Evaluate DAVSOR saliency ordering rank maps.")
    parser.add_argument(
        "--pred-root",
        required=True,
        help="Directory containing rank_pred/<video>/<frame>.png.",
    )
    parser.add_argument("--davsor-root", default=os.getenv("DAVSOR_ROOT", "davsor"))
    parser.add_argument("--split", choices=sorted(SPLIT_DIRS), default="test")
    parser.add_argument(
        "--gt-root",
        default=None,
        help="Directory containing <video>/rank_smooth/<frame>.png. Defaults to davsor split root.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    pred_root = args.pred_root
    gt_root = args.gt_root or os.path.join(args.davsor_root, SPLIT_DIRS[args.split])

    total_sa_sor = 0.0
    total_sor = 0.0
    total_mae = 0.0
    valid_imgs = 0
    missing_gt = 0

    for pred_path in iter_pred_paths(pred_root):
        gt_path = gt_path_for_pred(pred_path, pred_root, gt_root)
        if not os.path.exists(gt_path):
            missing_gt += 1
            print(f"{pred_path}: No GT")
            continue

        gt_mask = load_rank_map(gt_path)
        pred_mask = load_rank_map(pred_path)
        if pred_mask.shape != gt_mask.shape:
            print(
                f"{pred_path}: shape mismatch pred={pred_mask.shape}, "
                f"gt={gt_mask.shape}"
            )
            assert False, "Mask and gt size should match in this version"

        sa_sor = SA_SOR(gt_mask, pred_mask, threshold=args.threshold)[0]
        sor = Siris_SOR(gt_mask, pred_mask, threshold=args.threshold)[0]
        if math.isnan(sa_sor):
            sa_sor = 0.0
        if sor is None:
            sor = 0.0

        mae = np.mean(np.abs(pred_mask.astype(float) - gt_mask.astype(float))) / 255
        valid_imgs += 1
        total_sa_sor += sa_sor
        total_sor += sor
        total_mae += mae

    if valid_imgs == 0:
        raise RuntimeError("No valid prediction/GT pairs were evaluated.")

    print(f"Valid images: {valid_imgs}")
    print(f"Missing GT: {missing_gt}")
    print("Avg SOR:", total_sor / valid_imgs)
    print("Avg Norm. SOR:", (1 + total_sor / valid_imgs) / 2)
    print("Avg SA-SOR:", total_sa_sor / valid_imgs)
    print("Avg Norm. SA-SOR:", (1 + total_sa_sor / valid_imgs) / 2)
    print("Avg MAE:", total_mae / valid_imgs)


if __name__ == "__main__":
    main()
