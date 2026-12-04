"""CascadePSP multi-scale loss: CE (OS8), 0.5*(L1+L2 + CE) (OS4), L1+L2 + SobelGrad (OS1)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SobelGradientLoss(nn.Module):
    """CascadePSP L1 loss on smoothed Sobel gradient magnitude with ignore-border erosion."""

    def __init__(self, alpha: float = 5.0, ignore_index: int = 255, eps: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.ignore_index = ignore_index
        self.eps = eps
        gx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        gy = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("gx", gx)
        self.register_buffer("gy", gy)

    def _grad_mag(self, u: torch.Tensor) -> torch.Tensor:
        c = u.shape[1]
        u_smooth = F.avg_pool2d(F.pad(u, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        u_pad = F.pad(u_smooth, (1, 1, 1, 1), mode="replicate")
        dx = F.conv2d(u_pad, self.gx.expand(c, 1, 3, 3), groups=c)
        dy = F.conv2d(u_pad, self.gy.expand(c, 1, 3, 3), groups=c)
        return torch.sqrt(dx * dx + dy * dy + self.eps)

    def forward(
        self,
        logits_os1: torch.Tensor,
        target: torch.Tensor,
        ignore_index: int | None = None,
    ) -> torch.Tensor:
        ign = self.ignore_index if ignore_index is None else ignore_index
        num_classes = logits_os1.shape[1]
        valid = (target != ign).float().unsqueeze(1)
        # Erode valid region by 2 px (5x5 footprint of 3x3 mean + 3x3 Sobel) to avoid pad edges.
        valid_inner = 1.0 - F.max_pool2d(1.0 - valid, kernel_size=5, stride=1, padding=2)
        safe_target = target.clamp(0, num_classes - 1)
        gt_onehot = F.one_hot(safe_target, num_classes).permute(0, 3, 1, 2).float()
        gt_fg = gt_onehot[:, 1:] * valid
        pred_fg = F.softmax(logits_os1, dim=1)[:, 1:] * valid
        diff = torch.abs(self._grad_mag(gt_fg) - self._grad_mag(pred_fg)) * valid_inner
        denom = (valid_inner.sum() * gt_fg.shape[1]).clamp_min(1.0)
        return self.alpha * diff.sum() / denom


def masked_l1_l2_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = 255,
) -> torch.Tensor:
    """Compute masked L1 + L2 loss on foreground probabilities, ignoring padded pixels."""
    num_classes = logits.shape[1]
    valid = (target != ignore_index).float().unsqueeze(1)
    safe_target = target.clamp(0, num_classes - 1)
    gt_onehot = F.one_hot(safe_target, num_classes).permute(0, 3, 1, 2).float()
    gt_fg = gt_onehot[:, 1:]
    pred_fg = F.softmax(logits, dim=1)[:, 1:]
    diff = (pred_fg - gt_fg) * valid
    denom = (valid.sum() * gt_fg.shape[1]).clamp_min(1.0)
    l1 = torch.abs(diff).sum() / denom
    l2 = (diff * diff).sum() / denom
    return l1 + l2


class CascadePSPLoss(nn.Module):
    """Exact CascadePSP (CVPR 2020, Sec. 3.1) multi-scale objective:
    L = L_ce^8 + 0.5 * (L_l1l2^4 + L_ce^4) + L_l1l2^1 + L_grad^1
    """

    def __init__(self, alpha: float = 5.0, ignore_index: int = 255):
        super().__init__()
        self.ignore_index = ignore_index
        self.grad_loss = SobelGradientLoss(alpha=alpha, ignore_index=ignore_index)

    def forward(
        self,
        outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        target: torch.Tensor,
        ignore_index: int | None = None,
    ) -> torch.Tensor:
        ign = self.ignore_index if ignore_index is None else ignore_index
        logits_os8, logits_os4, logits_os1 = outputs
        full_size = target.shape[-2:]

        logits_os8_up = F.interpolate(logits_os8, size=full_size, mode="bilinear", align_corners=False)
        logits_os4_up = F.interpolate(logits_os4, size=full_size, mode="bilinear", align_corners=False)

        l_ce8 = F.cross_entropy(logits_os8_up, target, ignore_index=ign)
        l_ce4 = F.cross_entropy(logits_os4_up, target, ignore_index=ign)
        l_l1l2_4 = masked_l1_l2_loss(logits_os4_up, target, ignore_index=ign)
        l_l1l2_1 = masked_l1_l2_loss(logits_os1, target, ignore_index=ign)
        l_grad1 = self.grad_loss(logits_os1, target, ignore_index=ign)

        return l_ce8 + 0.5 * (l_l1l2_4 + l_ce4) + l_l1l2_1 + l_grad1
