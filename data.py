"""Data loader and eight paper-inspired augmentation variants.
Inputs: original images and binary PNG masks (0=Background, 255=Particle).
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageOps, ImageEnhance

BACKGROUND_VALUE = 0
PARTICLE_VALUE = 255
IGNORE_INDEX = 255
CLASSES = ("Background", "Particle")
CLASS_VALUES = {"Background": BACKGROUND_VALUE, "Particle": PARTICLE_VALUE}
NUM_CLASSES = len(CLASSES)

IMAGE_EXT = ".jpg"
MASK_EXT = ".png"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def resize_letterbox(img: Image.Image, mask: Image.Image, size: int):
    """Keep geometry and object pixels; fill padding with ignored labels."""
    w, h = img.size
    scale = min(size / w, size / h)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    img = img.resize(new_size, resample=Image.Resampling.BILINEAR)
    mask = mask.resize(new_size, resample=Image.Resampling.NEAREST)
    out_img = Image.new("RGB", (size, size), (0, 0, 0))
    out_mask = Image.new("L", (size, size), IGNORE_INDEX)
    xy = ((size - new_size[0]) // 2, (size - new_size[1]) // 2)
    out_img.paste(img, xy)
    out_mask.paste(mask, xy)
    return out_img, out_mask


def augment_variant(img, mask, n):
    # 1 original + 8 augmentations, corresponding to the operations in Section 3.1.
    if n == 1:
        return img.transpose(Image.Transpose.ROTATE_270), mask.transpose(Image.Transpose.ROTATE_270)
    if n == 2:
        return img.transpose(Image.Transpose.ROTATE_90), mask.transpose(Image.Transpose.ROTATE_90)
    if n == 3:
        return ImageEnhance.Brightness(img).enhance(1.20), mask
    if n == 4:
        return ImageEnhance.Contrast(img).enhance(1.20), mask
    if n == 5:
        return ImageEnhance.Sharpness(img).enhance(1.40), mask
    if n == 6:
        return ImageEnhance.Color(img).enhance(1.20), mask
    if n == 7:
        return ImageOps.mirror(img), ImageOps.mirror(mask)
    if n == 8:
        return ImageOps.flip(img), ImageOps.flip(mask)
    return img, mask


class BinaryMaskSource:
    """Shared index of image and binary mask pairs (0=Background, 255=Particle)."""
    def __init__(self, images, masks):
        self.root = Path(images).resolve()
        self.masks_root = Path(masks).resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.root}")
        if not self.masks_root.is_dir():
            raise FileNotFoundError(f"Mask directory not found: {self.masks_root}")

        imgs_by_stem = {
            path.stem: path
            for path in sorted(self.root.iterdir())
            if path.is_file() and path.suffix.lower() == IMAGE_EXT
        }
        masks_by_stem = {
            path.stem: path
            for path in sorted(self.masks_root.iterdir())
            if path.is_file() and path.suffix.lower() == MASK_EXT
        }

        self.image_ids = []
        self.img_files = {}
        self.mask_files = {}
        for stem, mask_path in sorted(masks_by_stem.items()):
            img_path = imgs_by_stem.get(stem)
            if img_path is None:
                raise FileNotFoundError(f"Missing image for binary mask: {mask_path.name}")
            self.image_ids.append(stem)
            self.img_files[stem] = img_path
            self.mask_files[stem] = mask_path

        if not self.image_ids:
            raise ValueError(f"No image/mask pairs found in {self.root} and {self.masks_root}")

        self.skipped = len(imgs_by_stem) - len(self.image_ids)
        digest = hashlib.sha256()
        for stem in self.image_ids:
            digest.update(stem.encode("utf-8"))
            digest.update(b"\0")
            digest.update(self.mask_files[stem].read_bytes())
            digest.update(b"\0")
        self.fingerprint = digest.hexdigest()

    def binary_mask(self, image_id) -> np.ndarray:
        """Load raw binary mask with values 0 (Background) and 255 (Particle)."""
        with Image.open(self.mask_files[image_id]) as source_mask:
            arr = np.asarray(source_mask.convert("L"), dtype=np.uint8)
        bad = np.setdiff1d(np.unique(arr), [BACKGROUND_VALUE, PARTICLE_VALUE])
        if bad.size:
            raise ValueError(
                f"Mask {image_id} contains invalid pixel values {bad.tolist()}; "
                f"expected only [{BACKGROUND_VALUE}, {PARTICLE_VALUE}]"
            )
        return arr

    def semantic_mask(self, image_id) -> np.ndarray:
        """Map binary mask values (0, 255) to contiguous class indices (0, 1)."""
        raw = self.binary_mask(image_id)
        return (raw == PARTICLE_VALUE).astype(np.uint8)


class ParticleDataset(Dataset):
    def __init__(self, source, image_ids=None, size=640, augment=False):
        self.source = source
        self.image_ids = list(source.image_ids if image_ids is None else image_ids)
        self.size = size
        self.augment = augment
        self.img_files = source.img_files
        if size <= 0 or not set(self.image_ids).issubset(source.image_ids):
            raise ValueError("Invalid image IDs or input size")

    def __len__(self):
        return len(self.image_ids) * (9 if self.augment else 1)

    def __getitem__(self, i):
        n = i % 9 if self.augment else 0
        stem = self.image_ids[i // 9] if self.augment else self.image_ids[i]
        with Image.open(self.img_files[stem]) as source_image:
            img = source_image.convert("RGB")
        # Semantic class indices (0=Background, 1=Particle) avoid colliding with
        # letterbox padding IGNORE_INDEX=255.
        mask = Image.fromarray(self.source.semantic_mask(stem))
        if img.size != mask.size:
            raise ValueError(f"Image/mask size mismatch: {stem}")
        img, mask = resize_letterbox(img, mask, self.size)
        if self.augment:
            img, mask = augment_variant(img, mask, n)
        image = np.asarray(img, dtype=np.float32) / 255.0
        label = np.asarray(mask, dtype=np.int64).copy()
        bad = np.setdiff1d(np.unique(label), [0, 1, IGNORE_INDEX])
        if bad.size:
            raise ValueError(f"Invalid class IDs in {stem}: {bad.tolist()}")
        image = (image - MEAN) / STD
        image = torch.from_numpy(image.transpose(2, 0, 1).copy())
        return image, torch.from_numpy(label), stem
