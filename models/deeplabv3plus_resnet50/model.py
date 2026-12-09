"""Standard DeepLabV3+ (ResNet-50) imported from segmentation-models-pytorch (smp)."""
from __future__ import annotations

import logging
import torch
from torch.nn import functional as F
import segmentation_models_pytorch as smp

from models.base import BaseSegModel, register_model


@register_model(
    "deeplabv3plus_resnet50",
    display_name="DeepLabV3+ (ResNet-50)",
    family="Atrous / ASPP CNN",
    backbone="resnet50 (OS=16, smp)",
)
class DeepLabV3PlusResNet50Seg(BaseSegModel):
    """Canonical DeepLabV3+ with ResNet-50 encoder built directly via `smp.DeepLabV3Plus`."""

    def __init__(self, n_classes: int = 2, imagenet_pretrained: bool = True):
        super().__init__()
        for name in ("timm.models._builder", "timm.models._hub", "huggingface_hub"):
            logging.getLogger(name).setLevel(logging.ERROR)
        self.net = smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights="imagenet" if imagenet_pretrained else None,
            encoder_output_stride=16,
            in_channels=3,
            classes=n_classes,
        )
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
