import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data.dataset import Dataset
from torchvision import transforms

from dataset.reseed import reseed


class FSSRefinementDataset(Dataset):
    """Pair class-wise COCO ground truth with HRNet masks using matching filenames."""

    def __init__(
        self,
        ground_truth_root,
        segment_root,
        sample_ids=None,
        augment=True,
        preserve_resolution=False,
    ):
        self.ground_truth_root = Path(ground_truth_root)
        self.segment_root = Path(segment_root)
        self.augment = augment
        self.preserve_resolution = preserve_resolution

        if not self.ground_truth_root.is_dir():
            raise FileNotFoundError(f"Ground-truth FSS directory not found: {self.ground_truth_root}")
        if not self.segment_root.is_dir():
            raise FileNotFoundError(f"Initial-segmentation FSS directory not found: {self.segment_root}")

        gt_classes = {p.name for p in self.ground_truth_root.iterdir() if p.is_dir()}
        seg_classes = {p.name for p in self.segment_root.iterdir() if p.is_dir()}
        if not gt_classes:
            raise ValueError(f"No class folders found in {self.ground_truth_root}")
        if gt_classes != seg_classes:
            raise ValueError(
                f"Ground-truth and segment class folders differ: "
                f"GT-only={sorted(gt_classes - seg_classes)}, "
                f"segment-only={sorted(seg_classes - gt_classes)}"
            )

        self.samples = []
        for class_name in sorted(gt_classes):
            gt_folder = self.ground_truth_root / class_name
            seg_folder = self.segment_root / class_name
            gt_masks = {p.stem: p for p in gt_folder.glob("*.png")}
            gt_images = {p.stem: p for p in gt_folder.glob("*.jpg")}
            seg_masks = {p.stem: p for p in seg_folder.glob("*.png")}
            if not gt_masks:
                raise ValueError(f"No ground-truth masks found in {gt_folder}")
            if set(gt_masks) != set(gt_images):
                raise ValueError(f"Ground-truth JPG/PNG filenames do not match in {gt_folder}")
            if set(gt_masks) != set(seg_masks):
                raise ValueError(
                    f"Ground-truth and segment mask filenames do not match in {class_name}: "
                    f"GT-only={sorted(set(gt_masks) - set(seg_masks))[:5]}, "
                    f"segment-only={sorted(set(seg_masks) - set(gt_masks))[:5]}"
                )
            self.samples.extend(
                (gt_images[stem], seg_masks[stem], gt_masks[stem], class_name, stem)
                for stem in sorted(gt_masks)
            )

        self.fingerprint = self._compute_fingerprint()

        available_ids = {
            f"{sample[3]}/{sample[4]}" for sample in self.samples
        }
        requested_ids = None if sample_ids is None else list(sample_ids)
        selected_ids = available_ids if requested_ids is None else set(requested_ids)
        if not selected_ids or not selected_ids.issubset(available_ids):
            raise ValueError("Selected sample IDs must be a nonempty dataset subset")
        if requested_ids is not None and len(selected_ids) != len(requested_ids):
            raise ValueError("Selected sample IDs must be unique")
        self.sample_ids = sorted(selected_ids)
        self.samples = [
            sample for sample in self.samples
            if f"{sample[3]}/{sample[4]}" in selected_ids
        ]

        if augment:
            geometry_transforms = []
            if not preserve_resolution:
                geometry_transforms.append(
                    transforms.RandomCrop((224, 224), pad_if_needed=True)
                )
            geometry_transforms.append(transforms.RandomHorizontalFlip())
            self.geometry_transform = transforms.Compose(geometry_transforms)
            self.image_augmentation = transforms.Compose([
                transforms.ColorJitter(0.2, 0.05, 0.05, 0),
                transforms.RandomGrayscale(),
            ])
            image_transforms = [self.image_augmentation]
        else:
            self.geometry_transform = None
            self.image_augmentation = None
            image_transforms = []
        self.im_transform = transforms.Compose(image_transforms + [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        self.gt_transform = transforms.ToTensor()
        self.seg_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

    def _compute_fingerprint(self):
        fingerprint = hashlib.sha256()
        for image_path, segment_path, gt_path, class_name, stem in self.samples:
            fingerprint.update(f"{class_name}\0{stem}\0".encode())
            for path in (image_path, segment_path, gt_path):
                stat = path.stat()
                fingerprint.update(
                    f"{path.name}\0{stat.st_size}\0{stat.st_mtime_ns}\0".encode()
                )
        return fingerprint.hexdigest()

    def __len__(self):
        return len(self.samples)

    def augment_full_resolution(self, image, segments, targets):
        if not self.augment or not self.preserve_resolution:
            raise ValueError(
                "Full-resolution augmentation requires augment=True and "
                "preserve_resolution=True"
            )

        seed = int(np.random.randint(2147483647))
        image = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
        reseed(seed)
        image = self.geometry_transform(image)
        image = self.image_augmentation(image)

        def transform_masks(masks):
            transformed = {}
            for class_name, mask in masks.items():
                mask_image = Image.fromarray(
                    np.asarray(mask, dtype=np.uint8) * 255,
                    mode="L",
                )
                reseed(seed)
                transformed[class_name] = (
                    np.asarray(self.geometry_transform(mask_image)) > 0
                )
            return transformed

        return (
            np.asarray(image),
            transform_masks(segments),
            transform_masks(targets),
        )

    def __getitem__(self, index):
        image_path, segment_path, gt_path, _, _ = self.samples[index]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        with Image.open(segment_path) as source:
            segment = source.convert("L")
        with Image.open(gt_path) as source:
            gt = source.convert("L")

        if image.size != segment.size or image.size != gt.size:
            raise ValueError(
                f"Image/ground-truth/segment dimensions differ for {image_path.stem}"
            )

        if self.augment:
            seed = int(np.random.randint(2147483647))
            reseed(seed)
            image = self.geometry_transform(image)
            reseed(seed)
            segment = self.geometry_transform(segment)
            reseed(seed)
            gt = self.geometry_transform(gt)

        image = self.im_transform(image)
        segment = self.seg_transform(segment)
        gt = self.gt_transform(gt)
        gt = (gt > 0.5).float()
        segment = (segment > 0).float() * 2 - 1
        return image, segment, gt
