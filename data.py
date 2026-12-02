"""Data loader and eight paper-inspired augmentation variants.
Inputs: original images and binary PNG masks (0=Background, 255=Particle).
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import random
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


def random_scale_crop(img: Image.Image, mask: Image.Image, scale_range=(0.85, 1.15)):
    """Apply aspect-preserving random zoom-in (crop) or zoom-out (pad with ignore)."""
    scale = random.uniform(*scale_range)
    if abs(scale - 1.0) < 1e-3:
        return img, mask
    w, h = img.size
    if scale > 1.0:
        crop_w = max(1, min(w, round(w / scale)))
        crop_h = max(1, min(h, round(h / scale)))
        x0 = random.randint(0, w - crop_w)
        y0 = random.randint(0, h - crop_h)
        box = (x0, y0, x0 + crop_w, y0 + crop_h)
        return img.crop(box), mask.crop(box)

    new_w = max(1, min(w, round(w * scale)))
    new_h = max(1, min(h, round(h * scale)))
    resized_img = img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    resized_mask = mask.resize((new_w, new_h), resample=Image.Resampling.NEAREST)
    out_img = Image.new("RGB", (w, h), (0, 0, 0))
    out_mask = Image.new("L", (w, h), IGNORE_INDEX)
    x0 = random.randint(0, w - new_w)
    y0 = random.randint(0, h - new_h)
    out_img.paste(resized_img, (x0, y0))
    out_mask.paste(resized_mask, (x0, y0))
    return out_img, out_mask


def augment_variant(img: Image.Image, mask: Image.Image, n: int):
    """Apply clean photometric jitter, full D4 geometry, and mild scale/crop before letterboxing.

    Variant 0 returns the unaugmented original; variants 1..8 sample fresh random
    augmentations each epoch. Photometric jitter runs first so it never sees
    black padding introduced by zoom-out or letterboxing.
    """
    if n == 0:
        return img, mask

    # 1) Bidirectional photometric jitter on clean image pixels (before any padding).
    if random.random() < 0.8:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.80, 1.20))
    if random.random() < 0.8:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.80, 1.20))
    if random.random() < 0.8:
        img = ImageEnhance.Color(img).enhance(random.uniform(0.80, 1.20))
    if random.random() < 0.8:
        img = ImageEnhance.Sharpness(img).enhance(random.uniform(0.70, 1.40))

    # 2) Full 8-way square symmetry: random 0/90/180/270 rotation + random H/V flips.
    rot = random.choice((
        None,
        Image.Transpose.ROTATE_90,
        Image.Transpose.ROTATE_180,
        Image.Transpose.ROTATE_270,
    ))
    if rot is not None:
        img = img.transpose(rot)
        mask = mask.transpose(rot)
    if random.random() < 0.5:
        img = ImageOps.mirror(img)
        mask = ImageOps.mirror(mask)
    if random.random() < 0.5:
        img = ImageOps.flip(img)
        mask = ImageOps.flip(mask)

    # 3) Mild aspect-preserving random zoom-in / zoom-out.
    if random.random() < 0.5:
        img, mask = random_scale_crop(img, mask, scale_range=(0.85, 1.15))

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
        if self.augment:
            img, mask = augment_variant(img, mask, n)
        img, mask = resize_letterbox(img, mask, self.size)
        image = np.asarray(img, dtype=np.float32) / 255.0
        label = np.asarray(mask, dtype=np.int64).copy()
        bad = np.setdiff1d(np.unique(label), [0, 1, IGNORE_INDEX])
        if bad.size:
            raise ValueError(f"Invalid class IDs in {stem}: {bad.tolist()}")
        image = (image - MEAN) / STD
        image = torch.from_numpy(image.transpose(2, 0, 1).copy())
        return image, torch.from_numpy(label), stem
