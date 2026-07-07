"""Rivet component-verification stage.

Uses the trained YOLO detector to count rivets on each test panel and compares
them against the *expected layout from the design spec* (here reconstructed from
the ground-truth grid). Any expected rivet with no matching detection is flagged
as MISSING -> the panel FAILS inspection. This mirrors the FACC task of
"verification of rivets" on a fuselage.

Run:  python src/rivets/verify_rivets.py
"""
import json
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from ultralytics import YOLO
from viz import BG, FG, GOOD, BAD

RIVET_DIR = C.ROOT / "data" / "rivets"
OUT = C.ROOT / "reports" / "rivets"
OUT.mkdir(parents=True, exist_ok=True)
IMG = 640
MATCH_TOL = 22            # px: a detection within this of an expected rivet = matched


def expected_positions(name):
    """Designed rivet grid = present (labels) + missing (meta)."""
    lab = (RIVET_DIR / "labels" / "test" / f"{name}.txt").read_text().strip()
    pres = []
    for ln in lab.splitlines():
        _, cx, cy, _, _ = ln.split()
        pres.append((float(cx) * IMG, float(cy) * IMG))
    meta = json.load(open(RIVET_DIR / "meta" / "test" / f"{name}.json"))
    exp = pres + [tuple(m) for m in meta["missing"]]
    return np.array(exp), np.array(meta["missing"], dtype=float).reshape(-1, 2)


def verify(model, name):
    img = cv2.imread(str(RIVET_DIR / "images" / "test" / f"{name}.png"))
    res = model.predict(img, conf=0.30, verbose=False)[0]
    det = res.boxes.xywh.cpu().numpy()[:, :2] if len(res.boxes) else np.empty((0, 2))
    exp, _ = expected_positions(name)

    missing = []
    for ex in exp:
        if len(det) == 0 or np.min(np.linalg.norm(det - ex, axis=1)) > MATCH_TOL:
            missing.append(ex)
    return img, det, exp, np.array(missing).reshape(-1, 2)


def annotate(img, det, missing):
    vis = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()
    for (x, y) in det:
        cv2.circle(vis, (int(x), int(y)), 16, (52, 211, 153), 2)     # detected = green
    for (x, y) in missing:
        cv2.drawMarker(vis, (int(x), int(y)), (248, 113, 113),
                       cv2.MARKER_TILTED_CROSS, 26, 3)               # missing = red X
        cv2.circle(vis, (int(x), int(y)), 18, (248, 113, 113), 2)
    return vis


def main():
    weights = RIVET_DIR / "runs" / "rivet_yolo" / "weights" / "best.pt"
    model = YOLO(str(weights))
    names = sorted(p.stem for p in (RIVET_DIR / "images" / "test").glob("*.png"))

    correct_verdict = 0
    count_err = []
    rows = []
    for name in names:
        img, det, exp, missing = verify(model, name)
        meta = json.load(open(RIVET_DIR / "meta" / "test" / f"{name}.json"))
        true_defective = meta["expected"] != meta["present"]
        pred_defective = len(missing) > 0
        correct_verdict += (true_defective == pred_defective)
        count_err.append(abs(len(det) - meta["present"]))
        rows.append((name, img, det, exp, missing, meta))

    n = len(names)
    verdict_acc = correct_verdict / n
    mae = float(np.mean(count_err))
    metrics = {"n_test_panels": n, "verdict_accuracy": round(verdict_acc, 4),
               "count_mae": round(mae, 4),
               "panels_with_missing_defect": int(sum(
                   r[5]["expected"] != r[5]["present"] for r in rows))}
    json.dump(metrics, open(OUT / "rivet_metrics.json", "w"), indent=2)
    print("verdict accuracy:", verdict_acc, "| count MAE:", round(mae, 3))

    # figure 1: detection examples (6 panels, mixed pass/fail)
    _grid(rows, OUT / "rivet_detection_examples.png",
          "YOLO rivet detection + verification", k=6)
    # figure 2: focused verification cards (panels that actually have missing rivets)
    defective = [r for r in rows if r[5]["expected"] != r[5]["present"]][:3]
    _grid(defective or rows[:3], OUT / "rivet_verification.png",
          "Rivet verification — missing rivets flagged", k=3, cols=3)


def _grid(rows, path, title, k=6, cols=3):
    rows = rows[:k]
    r = int(np.ceil(len(rows) / cols))
    fig, axes = plt.subplots(r, cols, figsize=(cols * 3.6, r * 3.9), facecolor=BG)
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, img, det, exp, missing, meta) in zip(axes, rows):
        ax.imshow(annotate(img, det, missing))
        ok = len(missing) == 0
        ax.set_title(f"expected {len(exp)} · found {len(det)} · "
                     f"{'PASS' if ok else f'{len(missing)} MISSING · FAIL'}",
                     color=GOOD if ok else BAD, fontsize=9)
        ax.axis("off")
    for ax in axes[len(rows):]:
        ax.axis("off")
    fig.suptitle(title, color=FG, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=BG)
    plt.close(fig)
    print("saved", path.name)


if __name__ == "__main__":
    main()
