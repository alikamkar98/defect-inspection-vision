"""Interactive inspection station (Streamlit).

Upload a part image -> the trained PatchCore model returns a PASS/FAIL verdict
and a heatmap localising any anomaly. Mirrors the deployment UI described in the
FACC drone-fuselage inspection brief.

Run:  streamlit run src/app.py
"""
import json

import numpy as np
import streamlit as st
import torch
from PIL import Image

import config as C
import data as D
from features import FeatureExtractor
from patchcore import PatchCore

st.set_page_config(page_title="Defect Inspection Station", layout="wide")


def _overlay(img, amap):
    import matplotlib.cm as cm
    a = (amap - amap.min()) / (np.ptp(amap) + 1e-8)
    heat = cm.jet(a)[..., :3]
    return np.clip(0.55 * img + 0.45 * heat, 0, 1)


@st.cache_resource
def get_extractor():
    return FeatureExtractor(C.BACKBONE)


@st.cache_resource
def get_model(cat):
    m = PatchCore(get_extractor())
    m.load(C.DATA_PROC / f"{cat}_bank.pt")
    return m


@st.cache_data
def get_metrics():
    return {r["category"]: r for r in json.load(open(C.DATA_PROC / "metrics.json"))}


st.title("🛩️  AI Defect Inspection Station")
st.caption("Unsupervised anomaly detection (PatchCore) — trained only on "
           "defect-free parts. Upload a component to inspect it.")

metrics = get_metrics()
cats = [c for c in C.CATEGORIES if (C.DATA_PROC / f"{c}_bank.pt").exists()]
col_cfg, _ = st.columns([1, 3])
cat = col_cfg.selectbox("Part type", cats)
m = metrics.get(cat, {})
threshold = m.get("threshold", 1.0)

st.sidebar.header("Model card")
st.sidebar.metric("Image AUROC", f"{m.get('image_auroc', 0):.3f}")
st.sidebar.metric("Recall (defects caught)", f"{m.get('recall', 0):.0%}")
st.sidebar.metric("Precision", f"{m.get('precision', 0):.0%}")
st.sidebar.write(f"Backbone: `{m.get('backbone', C.BACKBONE)}`")
st.sidebar.write(f"Memory bank: {m.get('bank_size', 0):,} normal patches")

upload = st.file_uploader("Upload a part image", type=["png", "jpg", "jpeg"])
if st.button("Use a random test defect") and not upload:
    paths, labels = D.list_split(cat, "test")
    defects = [p for p, l in zip(paths, labels) if l == 1]
    st.session_state["sample"] = str(np.random.choice(defects))

path = None
if upload:
    img = Image.open(upload).convert("RGB")
    tmp = C.DATA_PROC / "_upload.png"
    img.save(tmp)
    path = tmp
elif "sample" in st.session_state:
    path = st.session_state["sample"]

if path:
    model = get_model(cat)
    batch = torch.stack([D._load(path)])
    score, amap = model.score(batch)
    score, amap = float(score[0]), amap[0]
    verdict = score >= threshold

    c1, c2 = st.columns(2)
    disp = D.load_image_display(path)
    c1.image(disp, caption="Input", use_container_width=True)
    c2.image(_overlay(disp, amap), caption="Anomaly heatmap",
             use_container_width=True)

    if verdict:
        st.error(f"### ❌ FAIL — anomaly score {score:.1f} ≥ threshold {threshold:.1f}")
    else:
        st.success(f"### ✅ PASS — anomaly score {score:.1f} < threshold {threshold:.1f}")
