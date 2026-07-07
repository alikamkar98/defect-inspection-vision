% AI Defect Inspection — The Whole Project, Explained
% Ali Monshizadeh · www.kamkar-ai.com
% github.com/alikamkar98/defect-inspection-vision

---

# 1. What this project is — in one paragraph

This project is an **automatic visual quality-inspector for manufactured parts**.
You show it a photo of a part — a metal fastener, a cable, a riveted panel — and
it answers two questions: **"Is anything wrong with this part?"** and, if so,
**"where exactly is the problem?"** It also **counts rivets** and tells you if any
are missing. It does all of this having **never been shown a single defective
part during training** — it learned only from good parts. The system reaches
**99% accuracy** at telling good parts from defective ones.

> **The one-sentence version for a non-technical reader:** we taught a computer
> what a *perfect* part looks like, so thoroughly that anything even slightly
> wrong immediately stands out to it — the same way you would instantly notice a
> single crooked tile on an otherwise perfect wall.

---

# 2. Why we built it (the real-world problem)

Factories that make safety-critical parts — aircraft components, drones, medical
devices — must inspect **every single part**. Today this is often done by people
looking at parts by eye, which is slow, expensive, and inconsistent (a tired
inspector at the end of a shift misses things). The goal is to let a camera and a
computer do the first pass automatically, flagging suspicious parts for a human
to double-check.

This project was built to match a real internship at **FACC** (Austria's largest
aerospace company), whose task is *"AI-based inspection of drone fuselages —
verification of rivets, cables, labels, and other features, using anomaly
detection, image classification, and OCR."* Every part of this project maps to
that description.

### The hard part: why you can't just "train it on defects"

The obvious idea is: *collect photos of good parts and defective parts, label
them, and train the computer to tell them apart.* **In real manufacturing this
fails**, for three reasons:

1. **Defects are rare.** A good factory makes thousands of perfect parts for
   every defective one. You can't gather a balanced collection of defects.
2. **Defects are unpredictable.** A scratch, a crack, a missing rivet, corrosion,
   a smudge, a bent wire — you can't list every possible fault in advance. A
   system trained on the faults you *did* collect is blind to the ones you
   didn't.
3. **Labelling is slow and expensive.** Someone has to mark every fault by hand.

So the whole field flips the problem around, and so did we.

---

# 3. The core idea: learn "normal", then flag anything different

Instead of learning *what a defect looks like*, we learn **what normal looks
like** — extremely well — and then flag anything that deviates from it.

> **Analogy.** Imagine a bank teller trained to spot counterfeit money. They are
> never shown every possible fake — there are too many. Instead they handle
> thousands of *genuine* notes until "real money" is second nature. Then a fake
> feels wrong the instant they touch it, even a kind of fake they have never seen
> before. Our system works exactly like that: it studies only *good* parts, and
> defects reveal themselves by being different.

This approach is called **unsupervised anomaly detection** ("unsupervised" =
we never give it labelled examples of the thing we're looking for). It is the
standard, state-of-the-art approach for industrial inspection — and it matches
FACC's situation, where they already have plenty of good parts and only a
*partially labelled* set of defects.

---

# 4. What we actually built (three pieces)

| Piece | What it does | Real-world task it matches |
|---|---|---|
| **1. Anomaly detector** | Learns "normal" parts; flags & *localises* any defect with a heatmap | Detecting defects on fuselage skin / fasteners / cables |
| **2. Rivet verifier** | Detects and **counts** rivets, flags missing ones | "Verification of rivets" |
| **3. Inspection app** | A simple screen: upload a part → get PASS/FAIL + heatmap | The "user interface for testing and deployment" |

The rest of this document explains each piece: what it does, why we chose the
methods we did, and how the key code works.

---

# 5. The data we used

Real aerospace inspection photos are confidential, so we used **MVTec AD**, the
standard public benchmark for exactly this problem (published by MVTec, a German
machine-vision company). From it we took two categories chosen to match the FACC
task:

- **`metal_nut`** — a machined metal fastener. This is our **stand-in for a
  rivet**.
- **`cable`** — a multi-core cable (matches FACC's "cables").

For each part type the data is split the industrial way:

- **Training set:** *only good parts* (~220 images each). This is all the model
  learns from.
- **Test set:** good parts **and** defective parts (scratches, bends, missing
  wires, colour faults …). We use these **only to measure** how well the system
  works — never to train it.

This "train on good, test on both" split is the heart of anomaly detection, and
it mirrors FACC's "partially labelled dataset".

---

# 6. Piece 1 — the anomaly detector

## 6.1 The method: PatchCore (in plain words)

We use a method called **PatchCore**. Here is the whole idea without maths:

1. **Look at parts in small patches.** Instead of judging the whole image at
   once, the system breaks each part into a grid of small regions ("patches") —
   this corner, that edge, this bit of surface.
2. **Remember what normal patches look like.** From all the *good* training
   parts, it collects a big "memory" of how every normal patch looks.
3. **Judge a new part patch by patch.** For a new part, it asks of each patch:
   *"How similar is this to the most similar normal patch I remember?"* A patch
   that looks like nothing it has ever seen as normal is **anomalous**.
4. **Score and localise.** The part's overall score is its *worst* patch. Drawing
   every patch's "strangeness" back onto the image gives a **heatmap** that
   glows exactly where the defect is.

> **Why this is powerful:** the system can flag a *type* of defect it has never
> seen, because it isn't matching against known defects — it's measuring
> *distance from normal*.

## 6.2 Why these specific models

To compare patches we first need to turn each patch into numbers that capture
what it *looks like* (its texture, edges, shape). We do **not** train a network
from scratch for this — that would need huge data. Instead we borrow a network
that already learned to "see" from millions of images:

- **WideResNet-50** — a well-proven image network. We tap its *middle* layers,
  because those capture local texture and part-structure (exactly what matters
  for surface defects) rather than abstract concepts like "cat" or "car".
- **Vision Transformer (ViT)** — a newer, attention-based network, supported as
  an alternative backbone. It is included specifically because the FACC role asks
  for **Vision Transformer** experience, and it lets us show the same pipeline
  works with either a classical or a transformer "eye".

Crucially, these networks are **frozen** — we never change them. We only *read*
the features they already know how to produce. This is called **transfer
learning**, and it's why the whole thing trains in about two minutes instead of
days.

## 6.3 The key code, explained

**(a) Turning an image into patch-features** (`src/features.py`). We push the
image through the frozen network and grab two middle layers, then reshape the
result into a list of patch descriptors:

```python
fmap = torch.cat(maps, dim=1)            # combine two feature layers -> (B, C, h, w)
B, Cc, h, w = fmap.shape
self.grid = (h, w)                       # remember the patch grid, e.g. 16x16
return fmap.permute(0, 2, 3, 1).reshape(B, h * w, Cc)   # -> (B, N_patches, D)
```

Plain reading: *"Describe the image as a grid of patches; for each patch produce
a list of numbers that summarise how it looks."*

**(b) Building the memory of "normal"** (`src/patchcore.py`). We collect patch
descriptors from every good training image, then keep a **representative 10%**
using a "greedy coreset" — a trick that keeps the points that best *cover* the
variety of normal patches, so the memory stays small and fast without losing
information:

```python
def fit(self, loader):
    feats = []
    for batch in loader:
        f = self.ex(batch)                       # patch features of good images
        feats.append(f.reshape(-1, f.shape[-1]).cpu())
    feats = torch.cat(feats, 0)
    idx = greedy_coreset(feats, n_keep)          # keep a representative subset
    self.bank = feats[idx]                        # <- the "memory bank" of normal
```

Plain reading: *"Store a compact, representative memory of what all the normal
patches look like."*

**(c) Scoring a new part** (`src/patchcore.py`). For each patch of a new image we
find the distance to the *nearest* normal patch in memory. The image's score is
its worst patch; the per-patch distances become the heatmap:

```python
d = torch.cdist(chunk, self.bank)                # distance to every normal patch
patch_d = d.topk(K, largest=False).values.mean(1)  # distance to nearest normals
image_scores = patch_d.max(dim=1).values         # worst patch = the part's score
maps = F.interpolate(patch_d..., size=IMAGE)     # spread scores back onto image
```

Plain reading: *"How far is each patch from anything normal? The most abnormal
patch decides PASS/FAIL, and the map of distances shows where the trouble is."*

**(d) Turning a score into a decision** (`src/train_eval.py`). Finally we pick a
threshold. We choose the point that best balances "catch the defects" against
"don't false-alarm on good parts" (statistically, the best point on the ROC
curve):

```python
auroc = roc_auc_score(test_labels, scores)       # overall accuracy measure
op = int(np.argmax(tpr - fpr))                   # best balance point
threshold = float(thr[op])                       # score above this = FAIL
```

## 6.4 Results

The single headline number is **AUROC** (Area Under the ROC Curve): the
probability the system gives a *defective* part a higher suspicion score than a
*good* one. **1.0 is perfect; 0.5 is a coin-flip.**

| Part type | Image AUROC | Defects caught | False alarms |
|---|---|---|---|
| **metal_nut** (rivet analogue) | **1.000** | 100% | 0% |
| **cable** | **0.980** | 96% | ~6% |
| **Mean** | **0.990** | 98% | — |

...achieved with **zero** defective parts in training.

![Detection performance by part type](reports/figures/summary_auroc.png)

**Where the defects are — the heatmaps.** The system doesn't just say
"defective", it shows *where*. Red glows on the actual fault:

![Localised defects on metal fasteners](reports/heatmaps/metal_nut_heatmaps.png)

![Localised defects on cables — exposed / missing wires](reports/heatmaps/cable_heatmaps.png)

**The score separation.** Good parts (green) and defective parts (red) land in
clearly separated score ranges; the dashed line is the decision threshold:

![Good vs defect score separation, with ROC](reports/figures/metal_nut_score_dist.png)

---

# 7. Piece 2 — rivet detection & counting (YOLO)

## 7.1 Why a *different* method here

Anomaly detection answers *"is something wrong?"*. But "verifying rivets" is a
different question — *"are all the rivets that should be there actually there?"*
That is a **counting** problem: you must find each rivet individually and count
them. For finding-and-counting many small objects, the right tool is an **object
detector**, and the industry-standard one is **YOLO** (You Only Look Once). We
used **YOLOv8**.

## 7.2 The clever bit: making our own training data

Object detectors need thousands of images with every rivet boxed and labelled —
which we don't have, and which is exactly the real aerospace bottleneck. So we
**generated synthetic riveted panels by drawing them ourselves** (metal texture,
seams, dome-headed rivets, with some rivets deliberately left out). Because *we*
draw the rivets, **we know every rivet's exact location automatically** — perfect
labels, for free, with no manual work.

```python
# for every rivet we draw, we also write its perfect label:
lines.append(f"0 {cx/IMG} {cy/IMG} {bw} {bw}")   # class 0 = rivet, at (cx, cy)
```

This "train on synthetic, deploy on real" approach is a recognised, respected
technique for exactly this scarce-data situation — a strong point to raise in an
aerospace interview.

## 7.3 Training and verifying

We trained YOLOv8 on 240 synthetic panels for 40 short passes ("epochs"). Then
verification is simple logic: detect all rivets, compare against the expected
layout, and flag any expected position with no detected rivet as **MISSING**.

```python
for ex in expected_positions:                    # each rivet that SHOULD be there
    if nearest_detection_distance(ex) > TOL:     # ...but none was found nearby
        missing.append(ex)                       # -> flag it, panel FAILS
```

## 7.4 Results

| Metric | Value | Meaning |
|---|---|---|
| Detection **mAP@50** | **0.995** | near-perfect rivet detection |
| Counting error | **0.0** | never miscounts on the test panels |
| Missing-rivet verdict accuracy | **100%** | always right about pass/fail |

Green rings = detected rivets; red crosses = missing rivets → panel FAILS:

![Rivet verification — missing rivets flagged](reports/rivets/rivet_verification.png)

The detector's own training curves (accuracy climbing to ~99.5%):

![YOLO training curves](reports/rivets/yolo_training_curves.png)

---

# 8. Piece 3 — the inspection app

Finally, everything is wrapped in a small interactive app (built with
**Streamlit**) so a non-programmer can use it: pick a part type, upload an image,
and instantly get a **PASS/FAIL** verdict, the anomaly **heatmap**, and a
"model card" of the system's accuracy. This is the "user interface for testing
and deployment" the role asks for.

![The inspection station — live verdict](reports/figures/app_screenshot.png)

---

# 9. Which skills and tools this demonstrates

| Area | What was used | Why it matters here |
|---|---|---|
| **Language** | Python | The language of modern AI |
| **Deep learning** | PyTorch | Industry-standard framework (FACC asks for it) |
| **Models** | WideResNet-50, **Vision Transformer**, YOLOv8, PatchCore | The right model for each sub-task |
| **Technique** | Unsupervised anomaly detection, transfer learning, object detection, synthetic data | Matches how real inspection is done |
| **Computer vision** | OpenCV, image preprocessing, heatmaps | Handling and understanding images |
| **Evaluation** | AUROC, ROC, precision/recall, mAP | Proving the system actually works |
| **Delivery** | Streamlit app, Jupyter notebook, Git/GitHub | Turning research into a usable, shareable product |

---

# 10. How to run it yourself

```bash
pip install -r requirements.txt

python src/download_data.py     # fetch the part images
python src/train_eval.py        # learn "normal", test, produce all results
streamlit run src/app.py        # open the inspection app

# rivet module
python src/rivets/synth_panel.py
python src/rivets/train_rivets.py
python src/rivets/verify_rivets.py
```

There is also a **notebook** (`notebooks/defect_inspection_walkthrough.ipynb`)
that runs the whole pipeline with every result shown inline.

---

# 11. Mini-glossary (for the non-technical reader)

- **Model / network:** a computer program that has *learned* a skill from
  examples, rather than being explicitly programmed.
- **Training:** the process of the model learning from example data.
- **Unsupervised:** learning without labelled answers — here, learning "normal"
  from good parts only.
- **Anomaly:** something that differs from normal — our stand-in for a defect.
- **Feature:** a set of numbers that describes what something looks like.
- **Transfer learning:** reusing a network that already learned to see, instead
  of training one from scratch.
- **Heatmap:** a colour overlay showing *where* the model thinks the problem is.
- **AUROC:** a 0–1 accuracy score; 1.0 = perfect, 0.5 = random guessing.
- **YOLO / object detection:** finding and boxing individual objects (here,
  rivets) in an image.
- **mAP:** the standard accuracy score for object detectors.

---

*Project by Ali Monshizadeh — full code and results at
github.com/alikamkar98/defect-inspection-vision · portfolio at www.kamkar-ai.com*
