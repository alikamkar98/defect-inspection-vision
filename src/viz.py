"""All plotting: ROC curves, score distributions, heatmap overlays, summary.
Dark theme to match the kamkar-ai.com portfolio site."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
import data as D

BG = "#0b1220"
FG = "#e6edf3"
ACCENT = "#22d3ee"
GOOD = "#34d399"
BAD = "#f87171"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "axes.edgecolor": "#334155",
    "xtick.color": FG, "ytick.color": FG, "font.size": 11,
    "axes.titlecolor": FG,
})


def save_roc(fpr, tpr, auroc, cat):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, color=ACCENT, lw=2.5, label=f"AUROC = {auroc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="#64748b", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"{cat} — defect detection ROC")
    ax.legend(loc="lower right", facecolor=BG, edgecolor="#334155")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / f"{cat}_roc.png", dpi=130)
    plt.close(fig)


def save_score_dist(scores, labels, threshold, cat):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(scores[labels == 0], bins=25, color=GOOD, alpha=0.75, label="good")
    ax.hist(scores[labels == 1], bins=25, color=BAD, alpha=0.75, label="defect")
    ax.axvline(threshold, color=ACCENT, ls="--", lw=2, label="threshold")
    ax.set_xlabel("Anomaly score"); ax.set_ylabel("Count")
    ax.set_title(f"{cat} — anomaly-score separation")
    ax.legend(facecolor=BG, edgecolor="#334155")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / f"{cat}_score_dist.png", dpi=130)
    plt.close(fig)


def save_heatmap_grid(paths, maps, scores, labels, threshold, cat, n=6):
    """Overlay each anomaly map on its image, gating transparency by intensity
    so only the anomalous region glows (the rest stays clear)."""
    import matplotlib.cm as cm
    defect_idx = np.where(labels == 1)[0]
    # diversify defect types shown, then sort by score
    seen, picks = set(), []
    for i in defect_idx[np.argsort(-scores[defect_idx])]:
        t = paths[i].parent.name
        if t not in seen or len(picks) < n:
            picks.append(i); seen.add(t)
        if len(picks) == n:
            break
    picks = picks[:n]
    cols = 3
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.4))
    axes = np.atleast_1d(axes).ravel()
    for ax, i in zip(axes, picks):
        img = D.load_image_display(paths[i])
        a = maps[i]
        a = (a - a.min()) / (np.ptp(a) + 1e-8)          # per-image normalize
        gate = np.clip((a - 0.35) / 0.65, 0, 1) ** 1.3   # suppress background
        heat = cm.turbo(a)[..., :3]
        alpha = (gate * 0.7)[..., None]
        blended = np.clip(img * (1 - alpha) + heat * alpha, 0, 1)
        ax.imshow(blended)
        verdict = "FAIL" if scores[i] >= threshold else "pass"
        ax.set_title(f"{paths[i].parent.name}\nscore={scores[i]:.1f} · {verdict}",
                     color=BAD if verdict == "FAIL" else GOOD, fontsize=9)
        ax.axis("off")
    for ax in axes[len(picks):]:
        ax.axis("off")
    fig.suptitle(f"{cat} — localised defect heatmaps", color=FG, fontsize=13)
    fig.tight_layout()
    fig.savefig(C.HEATMAP_DIR / f"{cat}_heatmaps.png", dpi=130)
    plt.close(fig)


def save_summary(results, mean_auroc):
    cats = [r["category"] for r in results]
    aurocs = [r["image_auroc"] for r in results]
    recalls = [r["recall"] for r in results]
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - 0.2, aurocs, 0.4, color=ACCENT, label="image AUROC")
    ax.bar(x + 0.2, recalls, 0.4, color=GOOD, label="recall")
    ax.axhline(mean_auroc, color="#a78bfa", ls="--", lw=1.5,
               label=f"mean AUROC {mean_auroc:.3f}")
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.05); ax.set_ylabel("score")
    ax.set_title("Defect detection performance by part type")
    ax.legend(facecolor=BG, edgecolor="#334155")
    for i, v in enumerate(aurocs):
        ax.text(i - 0.2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9, color=FG)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "summary_auroc.png", dpi=130)
    plt.close(fig)
