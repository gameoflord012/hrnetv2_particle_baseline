"""HRNetV2-W32 + OCR (Object-Contextual Representations, Yuan et al., ECCV 2020).

Encoder is imported directly from `timm` (`hrnet_w32.ms_in1k`).
OCRHead follows the official HRNet-OCR / MMSegmentation design:
  - Auxiliary coarse segmentation head (weight 0.4)
  - SpatialGatherModule (class-weighted object region representations)
  - SpatialOCRModule (pixel-region scaled dot-product attention + fusion)
"""
from __future__ import annotations

import logging
import torch
from torch import nn
from torch.nn import functional as F
import timm

from models.base import BaseSegModel, register_model


class SpatialGatherModule(nn.Module):
    """Aggregate pixel features into K object-region representations via coarse soft masks."""

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = scale

    def forward(self, feats: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        # feats: (B, C, H, W), probs: (B, K, H, W)
        b, k, h, w = probs.shape
        c = feats.shape[1]
        probs = probs.view(b, k, h * w)
        probs = F.softmax(self.scale * probs, dim=2)  # Normalize spatially per class.
        feats_flat = feats.view(b, c, h * w).permute(0, 2, 1)  # (B, HW, C)
        ocr_context = torch.bmm(probs, feats_flat).permute(0, 2, 1).unsqueeze(3)  # (B, C, K, 1)
        return ocr_context


class ObjectAttentionBlock(nn.Module):
    """Compute pixel-to-region attention between pixel features and K region representations."""

    def __init__(self, in_channels: int, key_channels: int):
        super().__init__()
        self.key_channels = key_channels
        self.f_pixel = nn.Sequential(
            nn.Conv2d(in_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(key_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True),
        )
        self.f_object = nn.Sequential(
            nn.Conv2d(in_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(key_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True),
        )
        self.f_down = nn.Sequential(
            nn.Conv2d(in_channels, key_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(key_channels),
            nn.ReLU(inplace=True),
        )
        self.f_up = nn.Sequential(
            nn.Conv2d(key_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, proxy: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W), proxy: (B, C, K, 1)
        b, _, h, w = x.shape
        query = self.f_pixel(x).view(b, self.key_channels, -1).permute(0, 2, 1)  # (B, HW, Ck)
        key = self.f_object(proxy).view(b, self.key_channels, -1)                # (B, Ck, K)
        value = self.f_down(proxy).view(b, self.key_channels, -1).permute(0, 2, 1)  # (B, K, Ck)

        sim_map = torch.bmm(query, key) * (self.key_channels ** -0.5)            # (B, HW, K)
        sim_map = F.softmax(sim_map, dim=-1)

        context = torch.bmm(sim_map, value).permute(0, 2, 1).contiguous()        # (B, Ck, HW)
        context = context.view(b, self.key_channels, h, w)
        return self.f_up(context)


class SpatialOCRModule(nn.Module):
    """Augment pixel representations with object-contextual representations."""

    def __init__(self, in_channels: int, key_channels: int, out_channels: int, dropout: float = 0.05):
        super().__init__()
        self.object_context_block = ObjectAttentionBlock(in_channels, key_channels)
        self.conv_bn_dropout = nn.Sequential(
            nn.Conv2d(2 * in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
        )

    def forward(self, feats: torch.Tensor, proxy_feats: torch.Tensor) -> torch.Tensor:
        context = self.object_context_block(feats, proxy_feats)
        return self.conv_bn_dropout(torch.cat([context, feats], dim=1))


@register_model(
    "hrnet_w32_ocr",
    display_name="HRNetV2-W32 + OCR",
    family="Parallel High-Res CNN + Attention",
    backbone="hrnet_w32.ms_in1k",
)
class HRNetW32OCRSeg(BaseSegModel):
    """HRNetV2-W32 (`timm`) + Official OCRHead with auxiliary supervision (0.4)."""

    def __init__(
        self,
        n_classes: int = 2,
        imagenet_pretrained: bool = True,
        ocr_mid_channels: int = 512,
        ocr_key_channels: int = 256,
        aux_weight: float = 0.4,
    ):
        super().__init__()
        self.aux_weight = float(aux_weight)
        for name in ("timm.models._builder", "timm.models._hub", "huggingface_hub"):
            logging.getLogger(name).setLevel(logging.ERROR)
        self.encoder = timm.create_model(
            "hrnet_w32.ms_in1k",
            pretrained=imagenet_pretrained,
            features_only=True,
            feature_location="",
            out_indices=(1, 2, 3, 4),
        )
        in_channels = sum(self.encoder.feature_info.channels())

        # Coarse auxiliary head producing soft object region probabilities.
        self.aux_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, n_classes, kernel_size=1),
        )
        # Pixel representation projection before OCR.
        self.conv3x3_ocr = nn.Sequential(
            nn.Conv2d(in_channels, ocr_mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(ocr_mid_channels),
            nn.ReLU(inplace=True),
        )
        self.ocr_gather_head = SpatialGatherModule(scale=1.0)
        self.ocr_distri_head = SpatialOCRModule(
            in_channels=ocr_mid_channels,
            key_channels=ocr_key_channels,
            out_channels=ocr_mid_channels,
            dropout=0.05,
        )
        self.cls_head = nn.Conv2d(ocr_mid_channels, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(x)
        top_size = features[0].shape[-2:]
        fusion = torch.cat(
            [features[0]] + [
                F.interpolate(f, size=top_size, mode="bilinear", align_corners=False)
                for f in features[1:]
            ],
            dim=1,
        )
        aux_logits_low = self.aux_head(fusion)
        feats = self.conv3x3_ocr(fusion)
        context = self.ocr_gather_head(feats, aux_logits_low)
        ocr_feats = self.ocr_distri_head(feats, context)
        main_logits_low = self.cls_head(ocr_feats)

        out_size = x.shape[-2:]
        main_logits = F.interpolate(main_logits_low, size=out_size, mode="bilinear", align_corners=False)
        aux_logits = F.interpolate(aux_logits_low, size=out_size, mode="bilinear", align_corners=False)
        return main_logits, aux_logits

    def compute_loss(
        self,
        outputs: tuple[torch.Tensor, torch.Tensor],
        target: torch.Tensor,
        ignore_index: int = 255,
    ) -> torch.Tensor:
        main_logits, aux_logits = outputs
        loss_main = F.cross_entropy(main_logits, target, ignore_index=ignore_index)
        loss_aux = F.cross_entropy(aux_logits, target, ignore_index=ignore_index)
        return loss_main + self.aux_weight * loss_aux

    def compute_val_loss(
        self,
        outputs: tuple[torch.Tensor, torch.Tensor],
        target: torch.Tensor,
        ignore_index: int = 255,
    ) -> torch.Tensor:
        main_logits, _ = outputs
        return F.cross_entropy(main_logits, target, ignore_index=ignore_index)

    def predict(self, outputs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        main_logits, _ = outputs
        return torch.argmax(main_logits, dim=1)
