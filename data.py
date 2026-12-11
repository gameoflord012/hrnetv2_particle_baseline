"""Data loader and eight paper-inspired augmentation variants.
Inputs: original images and binary PNG masks (0=Background, 255=Particle).
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import random
import cv2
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


def apply_gamma(img: Image.Image, gamma: float) -> Image.Image:
    """Apply nonlinear gamma adjustment I' = 255 * (I / 255)^gamma via 256-entry LUT."""
    if abs(gamma - 1.0) < 1e-3:
        return img
    lut = np.clip(
        np.round(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0),
        0,
        255,
    ).astype(np.uint8)
    return Image.fromarray(cv2.LUT(np.asarray(img), lut), mode="RGB")


def random_rotate_scale(
    img: Image.Image,
    mask: Image.Image,
    angle_range: tuple[float, float] = (-45.0, 45.0),
    scale_range: tuple[float, float] = (0.5, 2.0),
    shift_limit: float = 0.0,
):
    """Apply single-pass affine rotation + scale + translation to avoid double interpolation.

    Exposed image borders are filled with black (0, 0, 0) matching resize_letterbox
    (avoiding reflected ghost particles), and mask borders use IGNORE_INDEX (255).
    """
    angle = random.uniform(*angle_range)
    scale = random.uniform(*scale_range)
    img_np = np.asarray(img)
    mask_np = np.asarray(mask)
    h, w = mask_np.shape[:2]
    tx = random.uniform(-shift_limit, shift_limit) * w if shift_limit > 0.0 else 0.0
    ty = random.uniform(-shift_limit, shift_limit) * h if shift_limit > 0.0 else 0.0
    if abs(angle) < 1e-3 and abs(scale - 1.0) < 1e-3 and abs(tx) < 1e-3 and abs(ty) < 1e-3:
        return img, mask

    center = ((w - 1) * 0.5, (h - 1) * 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty

    warped_img = cv2.warpAffine(
        img_np,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    warped_mask = cv2.warpAffine(
        mask_np,
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=int(IGNORE_INDEX),
    )
    return Image.fromarray(warped_img, mode="RGB"), Image.fromarray(warped_mask, mode="L")


AUG_MODES = ("random", "fixed9")


def fixed9_variant(img: Image.Image, mask: Image.Image, n: int):
    """Apply one of 9 deterministic independent augmentations (0=orig, 1..8 fixed ops)."""
    if n == 0:
        return img, mask
    if n == 1:
        return ImageOps.mirror(img), ImageOps.mirror(mask)
    if n == 2:
        return ImageOps.flip(img), ImageOps.flip(mask)
    if n == 3:
        return img.transpose(Image.Transpose.ROTATE_90), mask.transpose(Image.Transpose.ROTATE_90)
    if n == 4:
        return img.transpose(Image.Transpose.ROTATE_180), mask.transpose(Image.Transpose.ROTATE_180)
    if n == 5:
        return img.transpose(Image.Transpose.ROTATE_270), mask.transpose(Image.Transpose.ROTATE_270)
    if n == 6:
        return ImageEnhance.Brightness(img).enhance(1.20), mask
    if n == 7:
        return ImageEnhance.Contrast(img).enhance(1.20), mask
    if n == 8:
        return ImageEnhance.Sharpness(img).enhance(1.30), mask
    raise ValueError(f"Expected variant index in 0..8, got {n}")


def augment_variant(img: Image.Image, mask: Image.Image, n: int, aug_mode: str = "random"):
    """Apply either stochastic (`random`) or deterministic 9-way (`fixed9`) augmentation.

    Variant 0 always returns the unaugmented original. In `random` mode, variants
    1..8 sample fresh photometric jitter, full 360-degree rotation, H/V flips, and
    random scale each epoch. In `fixed9` mode, variants 1..8 apply 8 fixed single
    operations identically every epoch (for overfitting ablation studies).
    """
    if aug_mode == "fixed9":
        return fixed9_variant(img, mask, n)
    if aug_mode != "random":
        raise ValueError(f"Unknown aug_mode={aug_mode!r}; expected one of {AUG_MODES}")
    if n == 0:
        return img, mask

    # 1) Bidirectional photometric jitter on clean image pixels (before any border fill).
    if random.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.80, 1.20))
    if random.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.80, 1.20))
    if random.random() < 0.5:
        img = ImageEnhance.Color(img).enhance(random.uniform(0.80, 1.20))
    if random.random() < 0.5:
        img = ImageEnhance.Sharpness(img).enhance(random.uniform(0.70, 1.40))
    if random.random() < 0.5:
        img = apply_gamma(img, random.uniform(0.80, 1.25))

    # 2) Lossless 90-degree multiples + H/V flips (kept 0.5 for exact 50/50 symmetry).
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

    # 3) Single-pass affine: arbitrary angle in [-45, +45] (p=0.8, completing 0-360 deg),
    #    random zoom-in/zoom-out (0.5x to 2.0x, p=0.8), and random translation (±20%, p=0.8).
    angle_range = (-45.0, 45.0) if random.random() < 0.8 else (0.0, 0.0)
    scale_range = (0.5, 2.0) if random.random() < 0.8 else (1.0, 1.0)
    shift_limit = 0.20 if random.random() < 0.8 else 0.0
    img, mask = random_rotate_scale(
        img,
        mask,
        angle_range=angle_range,
        scale_range=scale_range,
        shift_limit=shift_limit,
    )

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
    def __init__(self, source, image_ids=None, size=640, augment=False, aug_mode="random"):
        if aug_mode not in AUG_MODES:
            raise ValueError(f"Unknown aug_mode={aug_mode!r}; expected one of {AUG_MODES}")
        self.source = source
        self.image_ids = list(source.image_ids if image_ids is None else image_ids)
        self.size = size
        self.augment = augment
        self.aug_mode = aug_mode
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
            img, mask = augment_variant(img, mask, n, aug_mode=self.aug_mode)
        img, mask = resize_letterbox(img, mask, self.size)
        image = np.asarray(img, dtype=np.float32) / 255.0
        label = np.asarray(mask, dtype=np.int64).copy()
        bad = np.setdiff1d(np.unique(label), [0, 1, IGNORE_INDEX])
        if bad.size:
            raise ValueError(f"Invalid class IDs in {stem}: {bad.tolist()}")
        image = (image - MEAN) / STD
        image = torch.from_numpy(image.transpose(2, 0, 1).copy())
        return image, torch.from_numpy(label), stem
