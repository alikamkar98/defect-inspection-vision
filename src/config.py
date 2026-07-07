"""Central configuration: paths, categories, and model hyper-parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"
HEATMAP_DIR = ROOT / "reports" / "heatmaps"
for d in (DATA_RAW, DATA_PROC, FIG_DIR, HEATMAP_DIR):
    d.mkdir(parents=True, exist_ok=True)

# HuggingFace mirror of the official MVTec-AD benchmark (ungated).
HF_REPO = "Voxel51/mvtec-ad"

# Categories to inspect. Chosen as direct analogues of the FACC drone-fuselage
# task: metal fasteners (rivets) and cables.
CATEGORIES = ["metal_nut", "cable"]

# --- PatchCore hyper-parameters ---
BACKBONE = "wide_resnet50_2"   # feature extractor; "vit_b_16" also supported
LAYERS = ("layer2", "layer3")  # mid-level feature hooks (locality + semantics)
IMAGE_SIZE = 256               # resize shorter side, then centre-crop
CORESET_RATIO = 0.10           # keep 10% of patch features (greedy coreset)
CORESET_MAX = 16000            # hard cap on memory-bank size (speed)
KNN_K = 3                      # neighbours for anomaly scoring
SEED = 42
