"""HRNetV2-W32 segmentation model with GroupNorm FCNHead (BN vs GN head ablation)."""
from __future__ import annotations

import logging
import torch
from torch import nn
from torch.nn import functional as F
import timm

from models.base import BaseSegModel, register_model


@register_model(
    "hrnet_w32_gn",
    display_name="HRNetV2-W32 (FCN-GN)",
    family="Parallel High-Res CNN",
    backbone="hrnet_w32.ms_in1k",
)
class HRNetW32GNSeg(BaseSegModel):
    def __init__(self, n_classes: int = 2, imagenet_pretrained: bool = True, num_groups: int = 32):
        super().__init__()
        for name in ("timm.models._builder", "timm.models._hub", "huggingface_hub"):
            logging.getLogger(name).setLevel(logging.ERROR)
        self.encoder = timm.create_model(
            "hrnet_w32.ms_in1k",
            pretrained=imagenet_pretrained,
            features_only=True,
            feature_location="",
            out_indices=(1, 2, 3, 4),
        )
        channels = sum(self.encoder.feature_info.channels())
        # HRNetV2 FCNHead with GroupNorm instead of BatchNorm (identical CE loss & encoder).
        self.seg_head = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(channels, n_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        top_size = features[0].shape[-2:]
        fusion = torch.cat(
            [features[0]] + [
                F.interpolate(f, size=top_size, mode="bilinear", align_corners=False)
                for f in features[1:]
            ],
            dim=1,
        )
        logits = self.seg_head(fusion)
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def compute_loss(
        self,
        outputs: torch.Tensor,
        target: torch.Tensor,
        ignore_index: int = 255,
    ) -> torch.Tensor:
        return F.cross_entropy(outputs, target, ignore_index=ignore_index)

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        return torch.argmax(outputs, dim=1)
