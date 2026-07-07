"""Train a YOLOv8 rivet detector on the synthetic riveted panels.
Run:  python src/rivets/train_rivets.py
"""
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from ultralytics import YOLO

RIVET_DIR = C.ROOT / "data" / "rivets"
RUNS = RIVET_DIR / "runs"


def main():
    model = YOLO("yolov8n.pt")             # tiny, fast; weights auto-download
    model.train(
        data=str(RIVET_DIR / "rivets.yaml"),
        epochs=40, imgsz=640, batch=16,
        project=str(RUNS), name="rivet_yolo", exist_ok=True,
        seed=42, verbose=True, plots=True,
    )
    metrics = model.val(project=str(RUNS), name="rivet_yolo_val", exist_ok=True)
    print("\nmAP50   =", round(float(metrics.box.map50), 4))
    print("mAP50-95=", round(float(metrics.box.map), 4))
    print("precision=", round(float(metrics.box.mp), 4),
          "recall=", round(float(metrics.box.mr), 4))
    best = RUNS / "rivet_yolo" / "weights" / "best.pt"
    print("best weights ->", best)


if __name__ == "__main__":
    main()
