# Dataset — MVTec AD (metal_nut & cable)

This project uses two categories from the **MVTec Anomaly Detection (MVTec AD)**
benchmark, chosen as direct analogues of the drone-fuselage inspection task:

- **`metal_nut`** — a machined metal fastener (a stand-in for **rivets**)
- **`cable`** — multi-core cable (labels/wiring inspection)

The images are **not committed** (they are large and redistribution is governed
by the MVTec license). Reproduce the exact local layout with:

```bash
python src/download_data.py
```

This pulls only the two categories from the ungated Voxel51 HuggingFace mirror
(`Voxel51/mvtec-ad`) and writes the standard structure:

```
data/raw/<category>/
├── train/good/          # defect-free images only (used to fit the model)
└── test/
    ├── good/            # held-out normal images
    └── <defect_type>/   # e.g. bent, scratch, cut, missing_cable ...
```

**License / citation.** MVTec AD is released for non-commercial research use.
Bergmann et al., *"MVTec AD — A Comprehensive Real-World Dataset for
Unsupervised Anomaly Detection"*, CVPR 2019.
