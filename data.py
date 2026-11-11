"""Data loader and eight paper-inspired augmentation variants.
Inputs: original images and COCO instances JSON; masks are decoded on demand.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import numpy as np
from pycocotools.coco import COCO
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageOps, ImageEnhance

CLASSES = {"Brush": 1, "Burr": 2, "Cast": 3}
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
    out_mask = Image.new("L", (size, size), 255)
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


class CocoSource:
    """Shared annotation index; never cache decoded masks or image pixels."""
    def __init__(self, annotations, images, verified_background=False):
        self.annotations = Path(annotations)
        self.root = Path(images).resolve()
        self.verified_background = verified_background
        self.fingerprint = hashlib.sha256(self.annotations.read_bytes()).hexdigest()
        self.coco = COCO(str(self.annotations))
        for key in ("images", "annotations", "categories"):
            records = self.coco.dataset[key]
            if len({r["id"] for r in records}) != len(records):
                raise ValueError(f"Duplicate COCO IDs in {key}")
        self.category_map = {c["id"]: CLASSES[c["name"]]
                             for c in self.coco.cats.values() if c["name"] in CLASSES}
        for ann in self.coco.anns.values():
            if ann["image_id"] not in self.coco.imgs:
                raise ValueError(f"Unknown image in annotation {ann['id']}")
            if ann["category_id"] not in self.category_map:
                raise ValueError(f"Unsupported category in annotation {ann['id']}; supported: {list(CLASSES)}")
            if not ann.get("segmentation"):
                raise ValueError(f"Annotation {ann['id']} has no segmentation; bbox-only labels are unsupported")
        self.image_ids = sorted(i for i in self.coco.imgs if self.coco.imgToAnns.get(i))
        self.skipped = len(self.coco.imgs) - len(self.image_ids)
        self.img_files = {}
        used = set()
        for image_id in self.image_ids:
            info = self.coco.imgs[image_id]
            if min(info["width"], info["height"]) <= 0:
                raise ValueError(f"Invalid dimensions for image {image_id}")
            name = info["file_name"].replace("\\", "/")
            path = (self.root / name).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError(f"Image path escapes image directory: {name}")
            if not path.is_file():
                path = self.root / Path(name).name  # CVAT export flattened on disk.
            if not path.is_file():
                raise FileNotFoundError(f"Missing COCO image: {name}")
            if path in used:
                raise ValueError(f"Multiple image IDs resolve to the same file: {path}")
            used.add(path)
            self.img_files[image_id] = path
        if not self.image_ids:
            raise ValueError("No segmented images found in COCO JSON")

    def semantic_mask(self, image_id):
        info = self.coco.imgs[image_id]
        # 0 remains unassigned while merging; 255 marks permanent conflicts.
        labels = np.zeros((info["height"], info["width"]), dtype=np.uint8)
        for ann in self.coco.imgToAnns[image_id]:
            class_id = self.category_map[ann["category_id"]]
            mask = self.coco.annToMask(ann).astype(bool)
            if mask.shape != labels.shape:
                raise ValueError(f"Segmentation dimensions mismatch: annotation {ann['id']}")
            conflict = mask & (labels != 0) & (labels != class_id)
            labels[mask & (labels == 0)] = class_id
            labels[conflict] = 255
        if not self.verified_background:
            labels[labels == 0] = 255
        return labels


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
        mask = Image.fromarray(self.source.semantic_mask(stem))
        if img.size != mask.size:
            raise ValueError(f"Image/mask size mismatch: {stem}")
        img, mask = resize_letterbox(img, mask, self.size)
        if self.augment:
            img, mask = augment_variant(img, mask, n)
        image = np.asarray(img, dtype=np.float32) / 255.0
        label = np.asarray(mask, dtype=np.int64).copy()
        bad = np.setdiff1d(np.unique(label), [0, 1, 2, 3, 255])
        if bad.size:
            raise ValueError(f"Invalid class IDs in {stem}: {bad.tolist()}")
        image = (image - MEAN) / STD
        image = torch.from_numpy(image.transpose(2, 0, 1).copy())
        return image, torch.from_numpy(label), stem
