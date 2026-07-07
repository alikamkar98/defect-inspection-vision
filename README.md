# AI Defect Inspection — Anomaly Detection for Manufactured Parts

An end-to-end **computer-vision inspection system** that detects defects in
manufactured parts **without ever being shown a defect during training**. It
implements **PatchCore** — a state-of-the-art *unsupervised* anomaly-detection
method — from scratch in PyTorch, on top of a frozen pretrained backbone
(WideResNet-50 or a **Vision Transformer**), and ships with an interactive
**inspection-station UI**.

> Built as an aerospace-style QA pipeline: the two part types inspected —
> **metal fasteners** (`metal_nut`, a rivet analogue) and **cables** — mirror
> real fuselage-inspection targets (rivets, cables, labels).

> **Pipeline:** Defect-free images → frozen backbone patch features → greedy
> coreset memory bank → nearest-neighbour anomaly scoring → PASS/FAIL + heatmap

## Why unsupervised (the core idea)

In real manufacturing, **good parts are abundant and defects are rare and
unpredictable** — you can't assemble a balanced "defect vs. no-defect" training
set, and a supervised classifier only ever learns the specific defects it was
shown. So instead of learning *"what a defect looks like"*, this system learns
*"what **normal** looks like"* from defect-free parts only, then flags anything
that deviates. Defect labels are used **only for evaluation**, never for fitting.

## Headline results

| Metric | Value |
|---|---|
| Part types inspected | **2** (metal_nut, cable) |
| Mean image-level **AUROC** | **0.990** |
| Defects caught (mean recall) | **98%** |
| Training defects used | **0** (unsupervised) |
| Backbone | **WideResNet-50** (frozen, ImageNet-pretrained) |
| Compute | single GPU, **~150 s** to fit per part type |

## Per-part performance

| Part type | Train (good) | Test | Test defects | Image AUROC | Recall | Precision |
|---|---|---|---|---|---|---|
| **metal_nut** (rivet analogue) | 220 | 115 | 93 | **1.000** | 1.00 | 1.00 |
| **cable** | 224 | 150 | 92 | **0.980** | 0.96 | 0.94 |
| **mean** | — | — | — | **0.990** | 0.98 | 0.97 |

![](reports/figures/summary_auroc.png)

## How it works

1. **Feature extraction.** Every image passes through a frozen, ImageNet-pretrained
   backbone. Mid-level feature maps (`layer2` + `layer3` for WideResNet, or the
   patch-token grid for the ViT) are read out as a grid of local **patch
   descriptors** — each describes a small region of the part.
2. **Memory bank + coreset.** All patch descriptors from the *good* training
   images are collected, then compressed with a **greedy k-center coreset** that
   keeps ~10% of points while preserving coverage of the feature cloud.
3. **Anomaly scoring.** For a new image, each patch is scored by its distance to
   the nearest normal patch in the bank. The **image score** is the worst patch;
   the **anomaly map** is every patch distance, upsampled and smoothed into a
   heatmap that *localises* the defect.
4. **Decision.** A threshold chosen by maximising Youden's J on the ROC turns the
   score into a PASS/FAIL verdict.

## Localised defect heatmaps

The model doesn't just say *defective* — it shows *where*.

| metal_nut | cable |
|---|---|
| ![](reports/heatmaps/metal_nut_heatmaps.png) | ![](reports/heatmaps/cable_heatmaps.png) |

## Score separation & ROC

| Anomaly-score separation | ROC |
|---|---|
| ![](reports/figures/metal_nut_score_dist.png) | ![](reports/figures/metal_nut_roc.png) |

## Interactive inspection station

A **Streamlit** app reproduces a deployment UI: choose a part type, upload an
image (or draw a random test defect), and get an instant verdict plus heatmap.

```bash
streamlit run src/app.py
```

![](reports/figures/app_screenshot.png)

## Component verification — rivet counting (YOLO)

Beyond anomaly detection, the FACC brief also calls for **verification of rivets**
— confirming every fastener that *should* be present actually *is*. This is a
detection-and-counting problem, so a second module trains a **YOLOv8** detector
and checks the detected rivets against the expected layout from the design spec.

Because real annotated rivet imagery is scarce (the classic aerospace data
problem), the detector is trained on **procedurally-generated riveted panels with
auto-generated bounding-box labels** — a synthetic-data pipeline that produces
perfect labels for free and is a legitimate stand-in for a fine-tune on real
inspection photos.

| Metric | Value |
|---|---|
| Rivet detection **mAP@50** | **0.995** (precision 1.00 · recall 1.00) |
| Counting error (MAE) | **0.0** rivets per panel |
| Missing-rivet **verdict accuracy** | **100%** (40 test panels) |
| Training data | 240 synthetic panels, labels auto-generated |

Detected rivets are ringed in **green**; any expected rivet with no matching
detection is flagged **red** and the panel **FAILs**.

![](reports/rivets/rivet_verification.png)

| YOLO training curves | Detector on validation panels |
|---|---|
| ![](reports/rivets/yolo_training_curves.png) | ![](reports/rivets/yolo_val_predictions.jpg) |

```bash
python src/rivets/synth_panel.py    # generate synthetic riveted panels + labels
python src/rivets/train_rivets.py   # train YOLOv8 detector
python src/rivets/verify_rivets.py  # detect, count, flag missing -> figures
```

## Project structure

```
defect-inspection-vision/
├── src/
│   ├── config.py          # paths, categories, hyper-parameters
│   ├── download_data.py   # pull MVTec categories into standard layout
│   ├── data.py            # image loading / preprocessing
│   ├── features.py        # frozen WideResNet / ViT patch-feature extractor
│   ├── patchcore.py       # PatchCore: coreset memory bank + kNN scoring
│   ├── train_eval.py      # fit on good, evaluate, export metrics + figures
│   ├── viz.py             # ROC / score / heatmap / summary plots
│   ├── app.py             # Streamlit inspection-station UI
│   └── rivets/            # YOLO rivet-detection + counting module
│       ├── synth_panel.py    # synthetic riveted panels + auto YOLO labels
│       ├── train_rivets.py   # train YOLOv8 rivet detector
│       └── verify_rivets.py  # detect, count, flag missing rivets
├── notebooks/
│   └── defect_inspection_walkthrough.ipynb  # runnable, outputs embedded
├── reports/figures/       # ROC, score distributions, summary
├── reports/heatmaps/      # localised defect overlays
├── reports/rivets/        # YOLO detection + verification figures
├── data/                  # datasets (git-ignored, reproducible)
├── requirements.txt
└── README.md
```

## Reproduce

```bash
pip install -r requirements.txt

python src/download_data.py   # fetch metal_nut + cable (ungated HF mirror)
python src/train_eval.py      # fit + evaluate + generate all figures
streamlit run src/app.py      # launch the inspection UI
```

Or run the whole thing interactively in the notebook (outputs already embedded):

```bash
jupyter notebook notebooks/defect_inspection_walkthrough.ipynb
```

## Tech stack

**Python** · **PyTorch** · **torchvision** (WideResNet-50 / ViT-B-16) ·
**Ultralytics YOLOv8** · **OpenCV** · **scikit-learn** · **PatchCore**
(implemented from scratch) · **Streamlit** · **Matplotlib**

## Dataset & method credits

- **MVTec AD** — Bergmann et al., *CVPR 2019*. Non-commercial research use.
- **PatchCore** — Roth et al., *"Towards Total Recall in Industrial Anomaly
  Detection"*, CVPR 2022.

---

*Portfolio project demonstrating applied computer vision for industrial quality
inspection: unsupervised anomaly detection, pretrained-backbone feature
transfer, Vision Transformers, defect localisation, and deployment UI.*
