"""Standard PSPNet segmentation model imported from segmentation-models-pytorch (smp)."""
from __future__ import annotations

import logging
import torch
from torch.nn import functional as F
import segmentation_models_pytorch as smp

from models.base import BaseSegModel, register_model


@register_model(
    "pspnet",
    display_name="PSPNet (ResNet-50)",
    family="Pyramid Pooling CNN",
    backbone="tu-resnet50 (OS=8, smp)",
)
class PSPNetSeg(BaseSegModel):
    """Canonical PSPNet built directly via `segmentation_models_pytorch.PSPNet`."""

    def __init__(self, n_classes: int = 2, imagenet_pretrained: bool = True):
        super().__init__()
        for name in ("timm.models._builder", "timm.models._hub", "huggingface_hub"):
            logging.getLogger(name).setLevel(logging.ERROR)
        self.net = smp.PSPNet(
            encoder_name="tu-resnet50",
            encoder_weights=True if imagenet_pretrained else None,
            encoder_depth=5,
            output_stride=8,
            upsampling=8,
            psp_out_channels=512,
            psp_dropout=0.2,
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
