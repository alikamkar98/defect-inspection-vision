"""Fit PatchCore on defect-free images, evaluate on the test split, and export
all metrics + figures used in the README and portfolio site.

Run:  python src/train_eval.py
"""
import json
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

import config as C
import data as D
from features import FeatureExtractor
from patchcore import PatchCore
from viz import save_roc, save_score_dist, save_heatmap_grid, save_summary

torch.manual_seed(C.SEED)
np.random.seed(C.SEED)


def run_category(cat: str, extractor) -> dict:
    print(f"\n=== {cat} ({C.BACKBONE}) ===")
    train_paths, _ = D.list_split(cat, "train")          # all 'good'
    test_paths, test_labels = D.list_split(cat, "test")
    test_labels = np.array(test_labels)

    t0 = time.time()
    model = PatchCore(extractor).fit(D.batches(train_paths))
    fit_s = time.time() - t0
    print(f"  fit on {len(train_paths)} good imgs | bank={model.bank.shape[0]} "
          f"patches | {fit_s:.1f}s")
    model.save(C.DATA_PROC / f"{cat}_bank.pt")

    scores, maps_all, paths_all = [], [], []
    for chunk_start in range(0, len(test_paths), 8):
        chunk = test_paths[chunk_start:chunk_start + 8]
        batch = torch.stack([D._load(p) for p in chunk])
        s, m = model.score(batch)
        scores.append(s)
        maps_all.append(m)
        paths_all.extend(chunk)
    scores = np.concatenate(scores)
    maps_all = np.concatenate(maps_all)

    auroc = roc_auc_score(test_labels, scores)
    fpr, tpr, thr = roc_curve(test_labels, scores)
    # operating point maximising Youden's J (balanced sensitivity/specificity)
    j = tpr - fpr
    op = int(np.argmax(j))
    threshold = float(thr[op])
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (test_labels == 1)).sum())
    fp = int(((pred == 1) & (test_labels == 0)).sum())
    fn = int(((pred == 0) & (test_labels == 1)).sum())
    tn = int(((pred == 0) & (test_labels == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else 0
    precision = tp / (tp + fp) if tp + fp else 0
    print(f"  image AUROC = {auroc:.3f} | recall={recall:.2f} "
          f"precision={precision:.2f} (TP{tp} FP{fp} FN{fn} TN{tn})")

    # figures
    save_roc(fpr, tpr, auroc, cat)
    save_score_dist(scores, test_labels, threshold, cat)
    save_heatmap_grid(paths_all, maps_all, scores, test_labels, threshold, cat)

    return {
        "category": cat, "backbone": C.BACKBONE,
        "n_train_good": len(train_paths), "n_test": len(test_paths),
        "n_test_defect": int(test_labels.sum()),
        "bank_size": int(model.bank.shape[0]),
        "image_auroc": round(float(auroc), 4),
        "recall": round(recall, 4), "precision": round(precision, 4),
        "threshold": threshold,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "fit_seconds": round(fit_s, 1),
    }


def main():
    extractor = FeatureExtractor(C.BACKBONE)
    print(f"device={extractor.device}  backbone={C.BACKBONE}")
    results = [run_category(cat, extractor) for cat in C.CATEGORIES]

    out = C.DATA_PROC / "metrics.json"
    json.dump(results, open(out, "w"), indent=2)
    mean_auroc = float(np.mean([r["image_auroc"] for r in results]))
    print(f"\nMean image AUROC over {len(results)} categories: {mean_auroc:.3f}")
    print(f"metrics -> {out}")
    save_summary(results, mean_auroc)


if __name__ == "__main__":
    main()
