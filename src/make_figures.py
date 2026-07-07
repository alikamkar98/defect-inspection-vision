"""Regenerate all report figures from saved memory banks (no re-fitting).
Run:  python src/make_figures.py
"""
import json

import numpy as np
import torch
from sklearn.metrics import roc_curve

import config as C
import data as D
from features import FeatureExtractor
from patchcore import PatchCore
from viz import save_roc, save_score_dist, save_heatmap_grid, save_summary

metrics = {r["category"]: r for r in json.load(open(C.DATA_PROC / "metrics.json"))}
ex = FeatureExtractor(C.BACKBONE)

for cat in C.CATEGORIES:
    m = metrics[cat]
    model = PatchCore(ex).load(C.DATA_PROC / f"{cat}_bank.pt")
    paths, labels = D.list_split(cat, "test")
    labels = np.array(labels)
    scores, maps = [], []
    for j in range(0, len(paths), 8):
        batch = torch.stack([D._load(p) for p in paths[j:j + 8]])
        s, mp = model.score(batch)
        scores.append(s); maps.append(mp)
    scores = np.concatenate(scores); maps = np.concatenate(maps)
    thr = m["threshold"]
    fpr, tpr, _ = roc_curve(labels, scores)
    save_roc(fpr, tpr, m["image_auroc"], cat)
    save_score_dist(scores, labels, thr, cat)
    save_heatmap_grid(paths, maps, scores, labels, thr, cat)
    print(f"{cat}: figures regenerated")

save_summary(list(metrics.values()), float(np.mean([r["image_auroc"] for r in metrics.values()])))
print("summary regenerated")
