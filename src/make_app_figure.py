"""Render a polished 'inspection report' panel (input | heatmap | verdict) that
mirrors the Streamlit UI, for the README / portfolio site.
Run:  python src/make_app_figure.py
"""
import json

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.patches import FancyBboxPatch

import config as C
import data as D
from features import FeatureExtractor
from patchcore import PatchCore
from viz import BG, FG, ACCENT, GOOD, BAD

metrics = {r["category"]: r for r in json.load(open(C.DATA_PROC / "metrics.json"))}
ex = FeatureExtractor(C.BACKBONE)


def inspect(cat, prefer_defect=True):
    m = PatchCore(ex).load(C.DATA_PROC / f"{cat}_bank.pt")
    paths, labels = D.list_split(cat, "test")
    idx = [i for i, l in enumerate(labels) if (l == 1) == prefer_defect]
    # score all candidates, pick a clear one
    best = None
    for i in idx:
        s, mp = m.score(torch.stack([D._load(paths[i])]))
        if best is None or (prefer_defect and s[0] > best[1]):
            best = (paths[i], float(s[0]), mp[0])
        if not prefer_defect:
            best = (paths[i], float(s[0]), mp[0]); break
    return best


fig = plt.figure(figsize=(11, 4.6), facecolor=BG)
fig.suptitle("AI Defect Inspection Station  ·  live verdict",
             color=FG, fontsize=15, weight="bold", x=0.5, y=0.98)

cat = "cable"
mrec = metrics[cat]
path, score, amap = inspect(cat, prefer_defect=True)
thr = mrec["threshold"]
img = D.load_image_display(path)
a = (amap - amap.min()) / (np.ptp(amap) + 1e-8)
gate = np.clip((a - 0.35) / 0.65, 0, 1) ** 1.3
heat = cm.turbo(a)[..., :3]
alpha = (gate * 0.75)[..., None]
overlay = np.clip(img * (1 - alpha) + heat * alpha, 0, 1)

ax1 = fig.add_axes([0.03, 0.08, 0.30, 0.78]); ax1.imshow(img); ax1.axis("off")
ax1.set_title("Input part", color=FG, fontsize=11)
ax2 = fig.add_axes([0.35, 0.08, 0.30, 0.78]); ax2.imshow(overlay); ax2.axis("off")
ax2.set_title("Anomaly heatmap", color=FG, fontsize=11)

# verdict / model card panel
ax3 = fig.add_axes([0.68, 0.08, 0.30, 0.78]); ax3.axis("off")
ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)
verdict = score >= thr
ax3.add_patch(FancyBboxPatch((0.03, 0.62), 0.94, 0.32,
              boxstyle="round,pad=0.02", linewidth=2,
              edgecolor=BAD if verdict else GOOD, facecolor="#161f2e"))
ax3.text(0.5, 0.83, "FAIL" if verdict else "PASS", ha="center",
         color=BAD if verdict else GOOD, fontsize=22, weight="bold")
ax3.text(0.5, 0.68, f"anomaly score {score:.1f}  ({'≥' if verdict else '<'} "
         f"threshold {thr:.1f})", ha="center", color=FG, fontsize=9)

rows = [("Part type", cat),
        ("Backbone", "WideResNet-50"),
        ("Image AUROC", f"{mrec['image_auroc']:.3f}"),
        ("Recall / Precision", f"{mrec['recall']:.0%} / {mrec['precision']:.0%}"),
        ("Memory bank", f"{mrec['bank_size']:,} normal patches"),
        ("Defects in training", "0  (unsupervised)")]
y = 0.52
for k, v in rows:
    ax3.text(0.05, y, k, color="#93a4bd", fontsize=9)
    ax3.text(0.95, y, v, color=FG, fontsize=9, ha="right", weight="bold")
    y -= 0.093

fig.savefig(C.FIG_DIR / "app_screenshot.png", dpi=140, facecolor=BG)
print("saved app_screenshot.png  verdict=", "FAIL" if verdict else "PASS",
      "score=", round(score, 2))
