"""Standard SegFormer-B4 (MiT-B4 + All-MLP decoder) imported from smp."""
from __future__ import annotations

import logging
import torch
from torch.nn import functional as F
import segmentation_models_pytorch as smp

from models.base import BaseSegModel, register_model


@register_model(
    "segformer_b4",
    display_name="SegFormer-B4",
    family="Hierarchical Vision Transformer",
    backbone="mit_b4 (smp)",
)
class SegFormerB4Seg(BaseSegModel):
    """Canonical SegFormer-B4 (MiT-B4 encoder + All-MLP decoder) via `smp.Segformer`."""

    def __init__(self, n_classes: int = 2, imagenet_pretrained: bool = True):
        super().__init__()
        for name in ("timm.models._builder", "timm.models._hub", "huggingface_hub"):
            logging.getLogger(name).setLevel(logging.ERROR)
        self.net = smp.Segformer(
            encoder_name="mit_b4",
            encoder_weights="imagenet" if imagenet_pretrained else None,
            in_channels=3,
            classes=n_classes,
        )
        # Expose backbone as self.encoder so BaseSegModel.freeze_encoder() works uniformly.
        self.encoder = self.net.encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def compute_loss(
        self,
        outputs: torch.Tensor,
        target: torch.Tensor,
        ignore_index: int = 255,
    ) -> torch.Tensor:
        return F.cross_entropy(outputs, target, ignore_index=ignore_index)

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        return torch.argmax(outputs, dim=1)
