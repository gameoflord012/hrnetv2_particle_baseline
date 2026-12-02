"""HRNetV2-W32 segmentation model: timm HRNet multi-resolution backbone + simple fusion head.
This is an adaptation of Xi et al. (2024), NOT the authors' released code.
"""
from __future__ import annotations

import logging
import torch
from torch import nn
from torch.nn import functional as F
import timm


class HRNetW32Seg(nn.Module):
    def __init__(self, n_classes: int = 2, imagenet_pretrained: bool = True):
        super().__init__()
        # timm provides the high-resolution HRNet stage-4 feature branches.
        # Empty feature_location avoids adding the classification-specific
        # channel-expansion head; out_indices exclude the first stem feature.
        # Silence expected classification-head key warnings from timm/HF Hub.
        for name in ("timm.models._builder", "timm.models._hub", "huggingface_hub"):
            logging.getLogger(name).setLevel(logging.ERROR)
        self.encoder = timm.create_model(
            "hrnet_w32.ms_in1k",
            pretrained=imagenet_pretrained,
            features_only=True,
            feature_location="",
            out_indices=(1, 2, 3, 4),
        )
        channels = self.encoder.feature_info.channels()
        self.seg_head = nn.Conv2d(sum(channels), n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        top_size = features[0].shape[-2:]
        fusion = torch.cat(
            [features[0]] + [F.interpolate(f, size=top_size, mode="bilinear", align_corners=False)
                             for f in features[1:]],
            dim=1,
        )
        logits = self.seg_head(fusion)
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def freeze_encoder(self, freeze: bool):
        for param in self.encoder.parameters():
            param.requires_grad_(not freeze)
        if freeze:
            self.encoder.eval()  # Also freeze running statistics in BatchNorm.
