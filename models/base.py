"""Base segmentation model interface and model registration API."""
from __future__ import annotations

from abc import ABC, abstractmethod
import torch
from torch import nn


class BaseSegModel(ABC, nn.Module):
    """Interface every segmentation architecture must implement."""

    encoder: nn.Module

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return pixel logits of shape (B, n_classes, H, W)."""

    def freeze_encoder(self, freeze: bool) -> None:
        for param in self.encoder.parameters():
            param.requires_grad_(not freeze)
        if freeze:
            self.encoder.eval()  # Also freeze running statistics in BatchNorm.

    def count_parameters(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


MODEL_REGISTRY: dict[str, type[BaseSegModel]] = {}
MODEL_META: dict[str, dict[str, str]] = {}


def register_model(
    name: str,
    *,
    display_name: str,
    family: str,
    backbone: str,
):
    """Class decorator to register a BaseSegModel implementation."""
    def decorator(cls: type[BaseSegModel]) -> type[BaseSegModel]:
        if not isinstance(cls, type) or not issubclass(cls, BaseSegModel):
            raise TypeError(f"{cls!r} must subclass BaseSegModel")
        if name in MODEL_REGISTRY:
            raise ValueError(f"Model '{name}' is already registered")
        MODEL_REGISTRY[name] = cls
        MODEL_META[name] = {
            "display_name": display_name,
            "family": family,
            "backbone": backbone,
        }
        return cls

    return decorator


def list_models() -> tuple[str, ...]:
    return tuple(MODEL_REGISTRY.keys())


def build_model(
    name: str,
    n_classes: int = 2,
    imagenet_pretrained: bool = True,
) -> BaseSegModel:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(list_models())}")
    return MODEL_REGISTRY[name](n_classes=n_classes, imagenet_pretrained=imagenet_pretrained)
