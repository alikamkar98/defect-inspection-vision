"""Image loading / preprocessing for MVTec-style folders."""
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

import config as C

# ImageNet normalization — required because the backbones are ImageNet-pretrained.
_TF = transforms.Compose([
    transforms.Resize(C.IMAGE_SIZE),
    transforms.CenterCrop(C.IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _load(path):
    return _TF(Image.open(path).convert("RGB"))


def list_split(category: str, split: str):
    """Return (paths, labels) where label 0 = good, 1 = defect."""
    base = C.DATA_RAW / category / split
    paths, labels = [], []
    for sub in sorted(base.iterdir()):
        if not sub.is_dir():
            continue
        lab = 0 if sub.name == "good" else 1
        for p in sorted(sub.glob("*.png")):
            paths.append(p)
            labels.append(lab)
    return paths, labels


def batches(paths, batch_size=8):
    for i in range(0, len(paths), batch_size):
        chunk = paths[i:i + batch_size]
        yield torch.stack([_load(p) for p in chunk])


def load_image_display(path):
    """Un-normalized image (H,W,3) in [0,1] for plotting overlays."""
    img = transforms.Resize(C.IMAGE_SIZE)(Image.open(path).convert("RGB"))
    img = transforms.CenterCrop(C.IMAGE_SIZE)(img)
    return torch.tensor(list(img.getdata()), dtype=torch.float32).reshape(
        C.IMAGE_SIZE, C.IMAGE_SIZE, 3).numpy() / 255.0
