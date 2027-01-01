"""Standard UPerNet (Swin-Base) imported from segmentation-models-pytorch (smp)."""
from __future__ import annotations

import logging
import torch
from torch.nn import functional as F
import segmentation_models_pytorch as smp

from models.base import BaseSegModel, register_model


@register_model(
    "upernet_swin_base",
    display_name="UPerNet (Swin-Base)",
    family="Hierarchical Vision Transformer",
    backbone="tu-swin_base_patch4_window7_224 (smp)",
)
class UPerNetSwinBaseSeg(BaseSegModel):
    """Canonical UPerNet decoder with Swin-Base backbone via `smp.UPerNet`."""

    def __init__(self, n_classes: int = 2, imagenet_pretrained: bool = True):
        super().__init__()
        for name in ("timm.models._builder", "timm.models._hub", "huggingface_hub"):
            logging.getLogger(name).setLevel(logging.ERROR)
        self.net = smp.UPerNet(
            encoder_name="tu-swin_base_patch4_window7_224",
            encoder_weights=True if imagenet_pretrained else None,
            in_channels=3,
            classes=n_classes,
            dynamic_img_size=True,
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
