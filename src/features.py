"""Frozen pretrained feature extractors for PatchCore.

Two backbones are supported so the same pipeline can be run with either a
convolutional or a Vision-Transformer feature space (the FACC role explicitly
asks for familiarity with Vision Transformers):

* ``wide_resnet50_2`` — the classic PatchCore backbone. We tap two mid-level
  blocks (layer2, layer3) whose receptive fields capture local texture and
  part-level structure, then align them on a common spatial grid.
* ``vit_b_16`` — a ViT whose patch-token grid is reshaped back into a spatial
  feature map, giving attention-based patch descriptors.

Everything runs in ``eval`` mode with gradients disabled: no training of the
backbone, we only *read* its learned features.
"""
from typing import List

import torch
import torch.nn.functional as F
from torchvision import models
from torchvision.models import Wide_ResNet50_2_Weights, ViT_B_16_Weights

import config as C


class FeatureExtractor(torch.nn.Module):
    def __init__(self, backbone: str = C.BACKBONE, device: str = "cuda"):
        super().__init__()
        self.backbone_name = backbone
        self.device = device if torch.cuda.is_available() else "cpu"

        if backbone == "wide_resnet50_2":
            net = models.wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
            self._feats = {}
            net.layer2.register_forward_hook(self._hook("layer2"))
            net.layer3.register_forward_hook(self._hook("layer3"))
            self.net = net
        elif backbone == "vit_b_16":
            self.net = models.vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"unknown backbone {backbone}")

        self.net.eval().to(self.device)
        for p in self.net.parameters():
            p.requires_grad_(False)

    def _hook(self, name):
        def fn(_m, _i, out):
            self._feats[name] = out
        return fn

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,3,H,W) normalized. Returns patch features (B, N_patches, D)."""
        x = x.to(self.device)
        if self.backbone_name == "wide_resnet50_2":
            self._feats = {}
            self.net(x)
            maps: List[torch.Tensor] = [self._feats[l] for l in C.LAYERS]
            # align every map to the coarsest (largest-receptive-field) grid
            ref = maps[-1].shape[-2:]
            maps = [F.adaptive_avg_pool2d(m, ref) if m.shape[-2:] != ref else m
                    for m in maps]
            fmap = torch.cat(maps, dim=1)                 # (B, C, h, w)
            B, Cc, h, w = fmap.shape
            self.grid = (h, w)
            return fmap.permute(0, 2, 3, 1).reshape(B, h * w, Cc)
        else:  # vit_b_16
            feats = self.net._process_input(x)
            n = feats.shape[0]
            cls = self.net.class_token.expand(n, -1, -1)
            feats = torch.cat([cls, feats], dim=1)
            feats = self.net.encoder(feats)[:, 1:, :]     # drop CLS token
            side = int(feats.shape[1] ** 0.5)
            self.grid = (side, side)
            return feats
