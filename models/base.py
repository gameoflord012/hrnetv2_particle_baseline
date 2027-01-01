"""Base segmentation model interface and model registration API."""
from __future__ import annotations

from abc import ABC, abstractmethod
import torch
from torch import nn


class BaseSegModel(ABC, nn.Module):
    """Interface every segmentation architecture must implement."""

    encoder: nn.Module

    @abstractmethod
    def forward(self, x: torch.Tensor):
        """Run forward pass; may return logits tensor or model-specific multi-scale outputs."""

    @abstractmethod
    def compute_loss(
        self,
        outputs,
        target: torch.Tensor,
        ignore_index: int = 255,
    ) -> torch.Tensor:
        """Compute training cost from forward outputs and target mask (0/1/ignore_index)."""

    def compute_val_loss(
        self,
        outputs,
        target: torch.Tensor,
        ignore_index: int = 255,
    ) -> torch.Tensor:
        """Compute validation cost (defaults to compute_loss; override when val cost differs)."""
        return self.compute_loss(outputs, target, ignore_index=ignore_index)

    @abstractmethod
    def predict(self, outputs) -> torch.Tensor:
        """Decode forward outputs into integer class mask (B, H, W) with values in {0, 1}."""

    def resolve_epochs(self, requested_epochs: int) -> int:
        """Number of epochs to run; non-iterative models can override to return 1."""
        return requested_epochs

    def train_epoch(
        self,
        train_loader,
        source,
        train_ids,
        device: torch.device,
        optimizer,
        *,
        ignore_index: int = 255,
        max_batches: int = 0,
        amp: bool = False,
        grad_accum: int = 1,
        scaler=None,
    ) -> float:
        """Run one standard gradient training epoch; non-gradient models override this hook."""
        self.train()
        if getattr(self, "_encoder_frozen", False):
            self.encoder.eval()
        use_amp = bool(amp) and device.type == "cuda"
        accum_steps = max(1, int(grad_accum))
        if use_amp and scaler is None:
            scaler = torch.amp.GradScaler("cuda", enabled=True)
        losses = []
        total_batches = min(len(train_loader), max_batches) if max_batches else len(train_loader)
        optimizer.zero_grad(set_to_none=True)
        steps_in_window = 0
        for batch_i, (x, y, _) in enumerate(train_loader):
            if max_batches and batch_i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = self(x)
                loss = self.compute_loss(outputs, y, ignore_index=ignore_index)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss; check that training masks contain valid labeled pixels")
            losses.append(loss.item())
            window_start = batch_i - steps_in_window
            window_size = min(accum_steps, max(1, total_batches - window_start))
            scaled_loss = loss / window_size
            if use_amp and scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            steps_in_window += 1
            is_last = (batch_i + 1) >= total_batches
            if steps_in_window >= accum_steps or is_last:
                if use_amp and scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps_in_window = 0
        return float(sum(losses) / max(1, len(losses)))

    def freeze_encoder(self, freeze: bool) -> None:
        self._encoder_frozen = bool(freeze)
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
