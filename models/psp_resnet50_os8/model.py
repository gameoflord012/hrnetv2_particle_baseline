"""Dilated ResNet-50 (OS=8) + PSPModule + 3-stage ResBlock Decoder + CascadePSP multi-scale loss."""
from __future__ import annotations

import logging
import torch
from torch import nn
import timm

from models.base import BaseSegModel, register_model
from models.psp_resnet50_os8.losses import CascadePSPLoss
from models.psp_resnet50_os8.modules import PSPModule, SegHead, UpsampleBlock


@register_model(
    "psp_resnet50_os8",
    display_name="PSP-ResNet50 (OS=8)",
    family="Dilated PSP + ResBlock Decoder",
    backbone="resnet50.a1_in1k (OS=8)",
)
class PSPResNet50OS8Seg(BaseSegModel):
    def __init__(
        self,
        n_classes: int = 2,
        imagenet_pretrained: bool = True,
        in_chans: int = 3,
        grad_alpha: float = 5.0,
    ):
        super().__init__()
        for name in ("timm.models._builder", "timm.models._hub", "huggingface_hub"):
            logging.getLogger(name).setLevel(logging.ERROR)

        # Dilated ResNet-50 (output_stride=8):
        # feats[0] = s2 (64, H/2, W/2), feats[1] = s4 (256, H/4, W/4),
        # feats[2] = layer2 (512, H/8), feats[3] = layer3 d=2 (1024, H/8),
        # feats[4] = f_s8 layer4 d=4 (2048, H/8).
        self.encoder = timm.create_model(
            "resnet50.a1_in1k",
            pretrained=imagenet_pretrained,
            features_only=True,
            output_stride=8,
            in_chans=in_chans,
        )
        self.psp = PSPModule(in_ch=2048, out_ch=1024, sizes=(1, 2, 3, 6))

        self.up1 = UpsampleBlock(in_ch=1024, skip_ch=256, out_ch=256)
        self.up2 = UpsampleBlock(in_ch=256, skip_ch=64, out_ch=64)
        self.up3 = UpsampleBlock(in_ch=64, skip_ch=in_chans, out_ch=32)

        self.head_os8 = SegHead(in_ch=1024, mid_ch=256, num_classes=n_classes)
        self.head_os4 = SegHead(in_ch=256, mid_ch=64, num_classes=n_classes)
        self.head_os1 = SegHead(in_ch=32, mid_ch=32, num_classes=n_classes)

        self.criterion = CascadePSPLoss(alpha=grad_alpha)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s1 = x
        encoder_needs_grad = any(p.requires_grad for p in self.encoder.parameters())
        with torch.set_grad_enabled(torch.is_grad_enabled() and encoder_needs_grad):
            feats = self.encoder(x)
        s2, s4, f_s8 = feats[0], feats[1], feats[4]

        p8 = self.psp(f_s8)
        d4 = self.up1(p8, s4)
        d2 = self.up2(d4, s2)
        d1 = self.up3(d2, s1)

        logits_os8 = self.head_os8(p8)
        logits_os4 = self.head_os4(d4)
        logits_os1 = self.head_os1(d1)
        return logits_os8, logits_os4, logits_os1

    def compute_loss(
        self,
        outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        target: torch.Tensor,
        ignore_index: int = 255,
    ) -> torch.Tensor:
        return self.criterion(outputs, target, ignore_index=ignore_index)

    def predict(self, outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        # Use finest stride-1 logits for inference & metrics.
        return torch.argmax(outputs[-1], dim=1)
