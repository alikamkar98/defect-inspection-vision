"""A compact, from-scratch implementation of PatchCore anomaly detection.

Core idea (unsupervised / one-class): learn what *normal* looks like, then flag
anything that deviates.

1. Pass defect-free ("good") training images through a frozen pretrained
   backbone and collect a bank of local *patch* feature vectors.
2. Compress that bank with a greedy **coreset** subsample so it stays small yet
   representative.
3. At test time, every patch of a new image is scored by its distance to the
   nearest normal patch in the bank. Far from anything normal => anomalous.
   * image score = the largest patch distance (worst region)
   * anomaly map = per-patch distances reshaped to the feature grid, upsampled
     and smoothed into a heatmap that localises the defect.

No defect labels are used to fit the model — only to *evaluate* it afterwards.
"""
import numpy as np
import torch
import torch.nn.functional as F

import config as C


def greedy_coreset(features: torch.Tensor, n_keep: int, seed: int = C.SEED):
    """Greedy k-center coreset: iteratively pick the point farthest from those
    already chosen, so the kept subset spans the feature cloud evenly."""
    device = features.device
    n = features.shape[0]
    n_keep = min(n_keep, n)
    g = torch.Generator(device="cpu").manual_seed(seed)
    start = torch.randint(0, n, (1,), generator=g).item()
    selected = [start]
    min_dist = torch.cdist(features, features[start:start + 1]).squeeze(1)
    for _ in range(n_keep - 1):
        idx = int(torch.argmax(min_dist).item())
        selected.append(idx)
        d = torch.cdist(features, features[idx:idx + 1]).squeeze(1)
        min_dist = torch.minimum(min_dist, d)
    return torch.tensor(selected, device=device)


class PatchCore:
    def __init__(self, extractor):
        self.ex = extractor
        self.bank = None          # (M, D) memory bank of normal patches
        self.grid = None          # feature-map grid (h, w)

    # ---- persistence --------------------------------------------------------
    def save(self, path):
        torch.save({"bank": self.bank.cpu(), "grid": self.ex.grid,
                    "backbone": self.ex.backbone_name}, path)

    def load(self, path):
        blob = torch.load(path, map_location=self.ex.device)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.bank = blob["bank"].to(dev)
        return self

    # ---- fit ----------------------------------------------------------------
    def fit(self, loader):
        feats = []
        for batch in loader:
            f = self.ex(batch)                 # (B, N, D)
            self.grid = self.ex.grid
            feats.append(f.reshape(-1, f.shape[-1]).cpu())
        feats = torch.cat(feats, 0)
        n_keep = min(C.CORESET_MAX, int(len(feats) * C.CORESET_RATIO))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        idx = greedy_coreset(feats.to(dev), n_keep).cpu()
        self.bank = feats[idx].to(dev)
        return self

    # ---- score --------------------------------------------------------------
    @torch.no_grad()
    def score(self, batch):
        """Return (image_scores [B], anomaly_maps [B,H,W]) for a batch."""
        f = self.ex(batch)                                   # (B, N, D)
        B, N, D = f.shape
        h, w = self.ex.grid
        flat = f.reshape(-1, D)
        # nearest-neighbour distance to the memory bank, in chunks (memory-safe)
        dists = []
        for chunk in torch.split(flat, 4096):
            d = torch.cdist(chunk, self.bank)                # (chunk, M)
            dists.append(d.topk(C.KNN_K, largest=False).values.mean(1))
        patch_d = torch.cat(dists).reshape(B, N)
        image_scores = patch_d.max(dim=1).values
        maps = patch_d.reshape(B, 1, h, w)
        maps = F.interpolate(maps, size=(C.IMAGE_SIZE, C.IMAGE_SIZE),
                             mode="bilinear", align_corners=False)
        maps = _gaussian_blur(maps, sigma=4).squeeze(1)
        return image_scores.cpu().numpy(), maps.cpu().numpy()


def _gaussian_blur(x, sigma=4):
    k = int(2 * round(3 * sigma) + 1)
    coords = torch.arange(k, device=x.device) - k // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).to(x.dtype)
    x = F.conv2d(x, g.view(1, 1, 1, k), padding=(0, k // 2))
    x = F.conv2d(x, g.view(1, 1, k, 1), padding=(k // 2, 0))
    return x
