"""Classical Otsu thresholding + morphological cleanup packaged as a BaseSegModel."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

from data import MEAN, NUM_CLASSES, PARTICLE_VALUE, STD
from models.base import BaseSegModel, register_model


def predict_otsu(
    rgb: np.ndarray,
    blur_ksize: int = 5,
    morph_ksize: int = 3,
    invert: bool = True,
) -> np.ndarray:
    """Segment particles from RGB image using Otsu thresholding + morphological open/close."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if blur_ksize > 1:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    flag = (cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
    _, mask = cv2.threshold(gray, 0, PARTICLE_VALUE, flag)
    if morph_ksize > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_ksize, morph_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _confmat_from_masks(gt_binary: np.ndarray, pred_binary: np.ndarray) -> torch.Tensor:
    gt = (gt_binary == PARTICLE_VALUE).astype(np.int64).ravel()
    pred = (pred_binary == PARTICLE_VALUE).astype(np.int64).ravel()
    counts = np.bincount(gt * NUM_CLASSES + pred, minlength=NUM_CLASSES * NUM_CLASSES)
    return torch.from_numpy(counts.reshape(NUM_CLASSES, NUM_CLASSES))


@register_model(
    "otsu_classical",
    display_name="Otsu + Morphology",
    family="Classical Image Processing",
    backbone="OpenCV Otsu + Morph",
)
class OtsuClassicalSeg(BaseSegModel):
    """Non-gradient classical baseline implementing the BaseSegModel interface.

    Hyperparameters (invert, blur_ksize, morph_ksize) are stored as buffers so
    checkpoints (`best.pt`) save/load cleanly with `preview/metrics.py`.
    """

    def __init__(self, n_classes: int = 2, imagenet_pretrained: bool = False):
        super().__init__()
        if n_classes != 2:
            raise ValueError("OtsuClassicalSeg only supports binary segmentation (n_classes=2)")
        self.encoder = nn.Identity()
        self.register_buffer("invert", torch.tensor(1, dtype=torch.int64))
        self.register_buffer("blur_ksize", torch.tensor(5, dtype=torch.int64))
        self.register_buffer("morph_ksize", torch.tensor(3, dtype=torch.int64))

    def resolve_epochs(self, requested_epochs: int) -> int:
        return 1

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
        **_kwargs,
    ) -> float:
        """Select Otsu blur/morphology/polarity strictly on train_ids (zero val leakage)."""
        best_cfg = None
        best_train_iou = -1.0
        for invert in (True, False):
            for blur_ksize in (0, 3, 5, 7):
                for morph_ksize in (0, 3, 5):
                    cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
                    for stem in train_ids:
                        with Image.open(source.img_files[stem]) as im:
                            rgb = np.asarray(im.convert("RGB"))
                        gt = source.binary_mask(stem)
                        pred = predict_otsu(
                            rgb,
                            blur_ksize=blur_ksize,
                            morph_ksize=morph_ksize,
                            invert=invert,
                        )
                        cm += _confmat_from_masks(gt, pred)
                    tp = int(cm[1, 1])
                    union = int(cm[1, 1] + cm[0, 1] + cm[1, 0])
                    score = tp / union if union else 0.0
                    if score > best_train_iou:
                        best_train_iou = score
                        best_cfg = {
                            "invert": invert,
                            "blur_ksize": blur_ksize,
                            "morph_ksize": morph_ksize,
                        }
        assert best_cfg is not None
        self.invert.fill_(1 if best_cfg["invert"] else 0)
        self.blur_ksize.fill_(best_cfg["blur_ksize"])
        self.morph_ksize.fill_(best_cfg["morph_ksize"])
        return 1.0 - best_train_iou

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run Otsu on each un-normalized image, cropping out exact-zero letterbox borders."""
        device = x.device
        mean = torch.as_tensor(MEAN, dtype=x.dtype, device=device).view(1, 3, 1, 1)
        std = torch.as_tensor(STD, dtype=x.dtype, device=device).view(1, 3, 1, 1)
        rgb_batch = ((x * std + mean).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        rgb_np = rgb_batch.permute(0, 2, 3, 1).cpu().numpy()

        invert = bool(int(self.invert.item()))
        blur_ksize = int(self.blur_ksize.item())
        morph_ksize = int(self.morph_ksize.item())

        preds = []
        for rgb in rgb_np:
            h, w, _ = rgb.shape
            # Exclude exact black letterbox padding rows/cols so Otsu threshold isn't skewed.
            non_zero_rows = np.where(rgb.max(axis=(1, 2)) > 0)[0]
            non_zero_cols = np.where(rgb.max(axis=(0, 2)) > 0)[0]
            out = np.zeros((h, w), dtype=np.int64)
            if non_zero_rows.size and non_zero_cols.size:
                r0, r1 = int(non_zero_rows[0]), int(non_zero_rows[-1]) + 1
                c0, c1 = int(non_zero_cols[0]), int(non_zero_cols[-1]) + 1
                mask = predict_otsu(
                    rgb[r0:r1, c0:c1],
                    blur_ksize=blur_ksize,
                    morph_ksize=morph_ksize,
                    invert=invert,
                )
                out[r0:r1, c0:c1] = (mask == PARTICLE_VALUE).astype(np.int64)
            preds.append(out)
        return torch.from_numpy(np.stack(preds, axis=0)).to(device)

    def compute_loss(
        self,
        outputs: torch.Tensor,
        target: torch.Tensor,
        ignore_index: int = 255,
    ) -> torch.Tensor:
        # Pixel error rate (0-1 loss) on valid pixels as a clean scalar validation cost.
        valid = target != ignore_index
        if not valid.any():
            return torch.tensor(0.0, device=outputs.device)
        return (outputs[valid] != target[valid]).float().mean()

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        return outputs.long()
