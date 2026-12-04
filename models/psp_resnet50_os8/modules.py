"""Building blocks for Dilated ResNet-50 (OS=8) + PSPModule + 3-stage ResBlock Decoder."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _PSPBranch(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool_size: int):
        super().__init__()
        self.pool_size = pool_size
        self.pool = nn.AdaptiveAvgPool2d(output_size=(pool_size, pool_size))
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(self.pool(x))
        # Guard k=1 branch against BatchNorm2d crash during batch_size=1 smoke tests.
        if not (self.pool_size == 1 and self.training and out.shape[0] == 1):
            out = self.bn(out)
        out = self.relu(out)
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)


class PSPModule(nn.Module):
    """Pyramid Pooling Module at Stride 8 with pooling sizes (1, 2, 3, 6)."""

    def __init__(self, in_ch: int = 2048, out_ch: int = 1024, sizes=(1, 2, 3, 6)):
        super().__init__()
        branch_ch = in_ch // len(sizes)
        self.branches = nn.ModuleList([
            _PSPBranch(in_ch, branch_ch, pool_size=k) for k in sizes
        ])
        concat_ch = in_ch + branch_ch * len(sizes)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(concat_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        priors = [branch(x) for branch in self.branches]
        return self.bottleneck(torch.cat([x, *priors], dim=1))


class ResBlock(nn.Module):
    """ResNet BasicBlock with optional 1x1 projection shortcut."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.main(x) + self.shortcut(x), inplace=True)


class UpsampleBlock(nn.Module):
    """Bilinear upsample + skip concat + 2 sequential ResBlocks."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.block1 = ResBlock(in_ch + skip_ch, out_ch)
        self.block2 = ResBlock(out_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x_cat = torch.cat([x_up, skip], dim=1)
        return self.block2(self.block1(x_cat))


class SegHead(nn.Module):
    """Two-layer 1x1 segmentation head returning raw class logits."""

    def __init__(self, in_ch: int, mid_ch: int, num_classes: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)
