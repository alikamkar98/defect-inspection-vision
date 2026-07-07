"""Synthetic riveted-fuselage-panel generator with auto-generated YOLO labels.

Real aerospace rivet-inspection data is scarce and expensive to label, so we
procedurally render metallic panels with a regular grid of dome-head rivets and
*know the exact position of every rivet* — giving perfect bounding-box labels
for free. Some rivets are randomly removed to create "missing rivet" defects,
which the verification stage must catch.

Outputs an Ultralytics-format dataset:

    data/rivets/
    ├── images/{train,val,test}/*.png
    ├── labels/{train,val,test}/*.txt      # YOLO: class cx cy w h  (normalized)
    ├── meta/{split}/*.json                # expected grid + missing positions
    └── rivets.yaml
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

RIVET_DIR = C.ROOT / "data" / "rivets"
IMG = 640
SEED = 42


def _metal_background(rng):
    """Brushed-metal panel: vertical gradient + horizontal streaks + noise."""
    base = int(rng.integers(120, 165))
    img = np.full((IMG, IMG, 3), base, np.uint8).astype(np.float32)
    grad = np.linspace(-25, 25, IMG).reshape(-1, 1)
    img += grad                                   # top-to-bottom lighting
    streaks = rng.normal(0, 6, (1, IMG, 1))       # brushed horizontal texture
    img += np.repeat(streaks, IMG, axis=0)
    img += rng.normal(0, 4, img.shape)            # fine grain
    # panel seams
    for x in (rng.integers(40, 120), IMG - rng.integers(40, 120)):
        cv2.line(img, (int(x), 0), (int(x), IMG), (float(base - 40),) * 3, 2)
    return np.clip(img, 0, 255)


def _draw_rivet(img, cx, cy, r, rng):
    """Dome-head rivet: base shadow + body + specular highlight."""
    overlay = img.copy()
    cv2.circle(overlay, (cx + 1, cy + 2), r + 1, (60, 60, 60), -1)      # drop shadow
    cv2.circle(overlay, (cx, cy), r, (150, 150, 155), -1)               # rivet body
    cv2.circle(overlay, (cx, cy), r, (90, 90, 95), 1)                   # rim
    hl = int(r * 0.4)
    cv2.circle(overlay, (cx - hl, cy - hl), max(2, hl), (225, 225, 230), -1)  # highlight
    img[:] = cv2.addWeighted(overlay, 0.95, img, 0.05, 0)


def make_panel(rng):
    img = _metal_background(rng)
    margin, spacing = 70, 78
    cols = (IMG - 2 * margin) // spacing + 1
    rows = cols
    r = rng.integers(11, 14)
    expected, present, missing = [], [], []
    n_missing = rng.integers(0, 4)                 # 0-3 missing rivets = defect
    miss_set = set(rng.choice(rows * cols, size=n_missing, replace=False)) if n_missing else set()

    k = 0
    for i in range(rows):
        for j in range(cols):
            cx = int(margin + j * spacing + rng.integers(-3, 4))
            cy = int(margin + i * spacing + rng.integers(-3, 4))
            expected.append((cx, cy))
            if k in miss_set:
                missing.append((cx, cy))            # leave a faint empty hole
                cv2.circle(img, (cx, cy), r - 3, (95, 95, 100), -1)
                cv2.circle(img, (cx, cy), r - 3, (70, 70, 75), 1)
            else:
                _draw_rivet(img, cx, cy, int(r), rng)
                present.append((cx, cy, int(r)))
            k += 1

    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img, present, expected, missing, int(r)


def _write(split, n, rng):
    (RIVET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (RIVET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    (RIVET_DIR / "meta" / split).mkdir(parents=True, exist_ok=True)
    for idx in range(n):
        img, present, expected, missing, r = make_panel(rng)
        name = f"panel_{idx:04d}"
        cv2.imwrite(str(RIVET_DIR / "images" / split / f"{name}.png"), img)
        # YOLO labels (class 0 = rivet)
        lines = []
        bw = (2 * r + 4) / IMG
        for cx, cy, rr in present:
            lines.append(f"0 {cx/IMG:.6f} {cy/IMG:.6f} {bw:.6f} {bw:.6f}")
        (RIVET_DIR / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
        json.dump({"expected": len(expected), "present": len(present),
                   "missing": missing},
                  open(RIVET_DIR / "meta" / split / f"{name}.json", "w"))
    print(f"  {split}: {n} panels")


def main():
    rng = np.random.default_rng(SEED)
    random.seed(SEED)
    print("Generating synthetic riveted panels ->", RIVET_DIR)
    _write("train", 240, rng)
    _write("val", 50, rng)
    _write("test", 40, rng)
    yaml = f"""# synthetic riveted-panel dataset (Ultralytics format)
path: {RIVET_DIR.as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: rivet
"""
    (RIVET_DIR / "rivets.yaml").write_text(yaml)
    print("wrote rivets.yaml")


if __name__ == "__main__":
    main()
