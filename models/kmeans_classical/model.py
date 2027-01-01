"""Paper-faithful 7-step classical binary mask pipeline as a BaseSegModel.

Implements Fig. 5 ("Prepossessing architecture") from:
Huynh et al., "Micro-particle classification using deep learning back propagation
and cnn algorithm", Int. J. Adv. Manuf. Technol. (2026):
  1. Sharpened
  2. Median blur
  3. K-means (2 clusters)
  4. Binary mask (foreground cluster selection)
  5. Morph CLOSE
  6. Morph OPEN
  7. Filled mask (final interior hole filling)
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn

from data import MEAN, NUM_CLASSES, PARTICLE_VALUE, STD
from models.base import BaseSegModel, register_model

SHARPEN_KERNEL = np.array(
    [
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0],
    ],
    dtype=np.float32,
)


def _kmeans_two_clusters(rgb: np.ndarray, median_ksize: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Steps 1-3: Sharpen -> Median blur -> K-means (K=2) on grayscale intensities."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Step 1: Sharpened
    sharpened = cv2.filter2D(gray, -1, SHARPEN_KERNEL)
    # Step 2: Median blur
    k = int(median_ksize)
    if k > 1:
        if k % 2 == 0:
            k += 1
        blurred = cv2.medianBlur(sharpened, k)
    else:
        blurred = sharpened
    # Step 3: K-means (2 clusters) with deterministic seed for reproducibility.
    pixels = blurred.reshape(-1, 1).astype(np.float32)
    if float(pixels.max() - pixels.min()) < 1e-6:
        labels = np.zeros(blurred.shape, dtype=np.int32)
        centers = np.array([float(pixels[0, 0]), float(pixels[0, 0])], dtype=np.float32)
        return labels, centers

    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels,
        2,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    return labels.reshape(blurred.shape), centers.reshape(-1)


def _postprocess_clusters(
    labels: np.ndarray,
    centers: np.ndarray,
    *,
    dark_foreground: bool = True,
    close_ksize: int = 5,
    open_ksize: int = 3,
) -> np.ndarray:
    """Steps 4-7: Binary mask -> Morph CLOSE -> Morph OPEN -> Filled mask."""
    # Step 4: Binary mask (select darker or brighter cluster as Particle=255).
    fg_cluster = int(np.argmin(centers)) if dark_foreground else int(np.argmax(centers))
    mask = np.where(labels == fg_cluster, PARTICLE_VALUE, 0).astype(np.uint8)

    # Step 5: Morph CLOSE (fill small internal gaps / specular reflections).
    if close_ksize > 1:
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    # Step 6: Morph OPEN (remove isolated background noise specks).
    if open_ksize > 1:
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)

    # Step 7: Filled mask (fill remaining interior holes via external contours).
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, contours, -1, int(PARTICLE_VALUE), thickness=cv2.FILLED)
    return filled


def predict_kmeans_7step(
    rgb: np.ndarray,
    *,
    dark_foreground: bool = True,
    median_ksize: int = 5,
    close_ksize: int = 5,
    open_ksize: int = 3,
) -> np.ndarray:
    """Run all 7 classical preprocessing steps from Fig. 5 to produce a 0/255 binary mask."""
    labels, centers = _kmeans_two_clusters(rgb, median_ksize=median_ksize)
    return _postprocess_clusters(
        labels,
        centers,
        dark_foreground=dark_foreground,
        close_ksize=close_ksize,
        open_ksize=open_ksize,
    )


def _confmat_from_masks(gt_binary: np.ndarray, pred_binary: np.ndarray) -> torch.Tensor:
    gt = (gt_binary == PARTICLE_VALUE).astype(np.int64).ravel()
    pred = (pred_binary == PARTICLE_VALUE).astype(np.int64).ravel()
    counts = np.bincount(gt * NUM_CLASSES + pred, minlength=NUM_CLASSES * NUM_CLASSES)
    return torch.from_numpy(counts.reshape(NUM_CLASSES, NUM_CLASSES))


@register_model(
    "kmeans_classical",
    display_name="K-Means 7-Step (Paper)",
    family="Classical Image Processing",
    backbone="Sharpen+Median+KMeans2+Morph+Fill",
)
class KMeansClassicalSeg(BaseSegModel):
    """7-step paper classical pipeline implementing the unified BaseSegModel interface."""

    def __init__(self, n_classes: int = 2, imagenet_pretrained: bool = False):
        super().__init__()
        if n_classes != 2:
            raise ValueError("KMeansClassicalSeg only supports binary segmentation (n_classes=2)")
        self.encoder = nn.Identity()
        self.register_buffer("dark_foreground", torch.tensor(1, dtype=torch.int64))
        self.register_buffer("median_ksize", torch.tensor(5, dtype=torch.int64))
        self.register_buffer("close_ksize", torch.tensor(5, dtype=torch.int64))
        self.register_buffer("open_ksize", torch.tensor(3, dtype=torch.int64))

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
        """Select 7-step classical hyperparameters strictly on train_ids (zero val leakage)."""
        images_and_gts: list[tuple[np.ndarray, np.ndarray]] = []
        for stem in train_ids:
            with Image.open(source.img_files[stem]) as im:
                rgb = np.asarray(im.convert("RGB"))
            gt = source.binary_mask(stem)
            images_and_gts.append((rgb, gt))

        best_cfg = None
        best_train_iou = -1.0
        for median_ksize in (3, 5):
            # Cache steps 1-3 (Sharpen -> Median -> K-means) once per median kernel size.
            clustered = [
                (_kmeans_two_clusters(rgb, median_ksize=median_ksize), gt)
                for rgb, gt in images_and_gts
            ]
            for dark_foreground in (True, False):
                for close_ksize in (3, 5, 7):
                    for open_ksize in (3, 5):
                        cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
                        for (labels, centers), gt in clustered:
                            pred = _postprocess_clusters(
                                labels,
                                centers,
                                dark_foreground=dark_foreground,
                                close_ksize=close_ksize,
                                open_ksize=open_ksize,
                            )
                            cm += _confmat_from_masks(gt, pred)
                        tp = int(cm[1, 1])
                        union = int(cm[1, 1] + cm[0, 1] + cm[1, 0])
                        score = tp / union if union else 0.0
                        if score > best_train_iou:
                            best_train_iou = score
                            best_cfg = {
                                "dark_foreground": dark_foreground,
                                "median_ksize": median_ksize,
                                "close_ksize": close_ksize,
                                "open_ksize": open_ksize,
                            }

        assert best_cfg is not None
        self.dark_foreground.fill_(1 if best_cfg["dark_foreground"] else 0)
        self.median_ksize.fill_(best_cfg["median_ksize"])
        self.close_ksize.fill_(best_cfg["close_ksize"])
        self.open_ksize.fill_(best_cfg["open_ksize"])
        return 1.0 - best_train_iou

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run 7-step classical pipeline on un-normalized RGB images, ignoring black letterbox borders."""
        device = x.device
        mean = torch.as_tensor(MEAN, dtype=x.dtype, device=device).view(1, 3, 1, 1)
        std = torch.as_tensor(STD, dtype=x.dtype, device=device).view(1, 3, 1, 1)
        rgb_batch = ((x * std + mean).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        rgb_np = rgb_batch.permute(0, 2, 3, 1).cpu().numpy()

        dark_foreground = bool(int(self.dark_foreground.item()))
        median_ksize = int(self.median_ksize.item())
        close_ksize = int(self.close_ksize.item())
        open_ksize = int(self.open_ksize.item())

        preds = []
        for rgb in rgb_np:
            h, w, _ = rgb.shape
            non_zero_rows = np.where(rgb.max(axis=(1, 2)) > 0)[0]
            non_zero_cols = np.where(rgb.max(axis=(0, 2)) > 0)[0]
            out = np.zeros((h, w), dtype=np.int64)
            if non_zero_rows.size and non_zero_cols.size:
                r0, r1 = int(non_zero_rows[0]), int(non_zero_rows[-1]) + 1
                c0, c1 = int(non_zero_cols[0]), int(non_zero_cols[-1]) + 1
                mask = predict_kmeans_7step(
                    rgb[r0:r1, c0:c1],
                    dark_foreground=dark_foreground,
                    median_ksize=median_ksize,
                    close_ksize=close_ksize,
                    open_ksize=open_ksize,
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
        valid = target != ignore_index
        if not valid.any():
            return torch.tensor(0.0, device=outputs.device)
        return (outputs[valid] != target[valid]).float().mean()

    def predict(self, outputs: torch.Tensor) -> torch.Tensor:
        return outputs.long()
