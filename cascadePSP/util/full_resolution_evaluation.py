import numpy as np
from PIL import Image
import torch

from util.confusion_matrix import (
    CLASS_NAMES,
    FOREGROUND_CLASSES,
    build_multiclass_confusion_matrix,
)


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _image_tensor(image):
    image = np.asarray(image, dtype=np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)


def _segment_tensor(mask):
    segment = np.where(mask, 1.0, -1.0).astype(np.float32)
    return torch.from_numpy(segment).unsqueeze(0).unsqueeze(0)


@torch.inference_mode()
def predict_full_resolution(model, image, segments, device):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be an RGB array")
    if set(segments) != set(FOREGROUND_CLASSES):
        raise ValueError(f"Segments must contain exactly {FOREGROUND_CLASSES}")

    height, width = image.shape[:2]
    if any(np.asarray(mask).shape != (height, width) for mask in segments.values()):
        raise ValueError("Image and segment masks must have matching dimensions")
    if height % 8 or width % 8:
        raise ValueError(
            "CascadePSP requires full-resolution dimensions divisible by 8"
        )

    image_input = _image_tensor(image).to(device)
    probabilities = {}
    for class_name in FOREGROUND_CLASSES:
        segment_input = _segment_tensor(segments[class_name]).to(device)
        output = model(image_input, segment_input)
        probability = output["pred_224"]
        if probability.shape != (1, 1, height, width):
            raise ValueError(
                "CascadePSP full-resolution output must match the input shape "
                f"(1, 1, {height}, {width})"
            )
        probabilities[class_name] = probability[0, 0].cpu().numpy()
    return probabilities


@torch.inference_mode()
def evaluate_full_resolution(model, samples, device, augmentation=None):
    samples_by_image = {}
    for image_path, segment_path, target_path, class_name, image_id in samples:
        class_samples = samples_by_image.setdefault(image_id, {})
        if class_name in class_samples:
            raise ValueError(
                f"Duplicate validation pair for {class_name}/{image_id}"
            )
        class_samples[class_name] = (image_path, segment_path, target_path)

    if not samples_by_image:
        raise ValueError("Full-resolution validation requires at least one sample")

    intersection = 0
    union = 0
    original_intersection = 0
    original_union = 0
    confusion_matrix = np.zeros(
        (len(CLASS_NAMES), len(CLASS_NAMES)),
        dtype=np.int64,
    )

    for image_id in sorted(samples_by_image):
        class_samples = samples_by_image[image_id]
        if set(class_samples) != set(FOREGROUND_CLASSES):
            raise ValueError(
                f"Validation pairs are incomplete for image {image_id}"
            )

        with Image.open(class_samples[FOREGROUND_CLASSES[0]][0]) as source:
            image = np.asarray(source.convert("RGB"))

        segments = {}
        targets = {}
        for class_name in FOREGROUND_CLASSES:
            _, segment_path, target_path = class_samples[class_name]
            with Image.open(segment_path) as source:
                segments[class_name] = np.asarray(source.convert("L")) > 0
            with Image.open(target_path) as source:
                targets[class_name] = np.asarray(source.convert("L")) > 0
        if any(
            mask.shape != image.shape[:2]
            for mask in (*segments.values(), *targets.values())
        ):
            raise ValueError(
                f"Image and masks have different dimensions for {image_id}"
            )
        if augmentation is not None:
            image, segments, targets = augmentation(image, segments, targets)
            if any(
                mask.shape != image.shape[:2]
                for mask in (*segments.values(), *targets.values())
            ):
                raise ValueError(
                    f"Augmented image and masks have different dimensions for "
                    f"{image_id}"
                )

        probabilities = predict_full_resolution(
            model,
            image,
            segments,
            device,
        )
        for class_name in FOREGROUND_CLASSES:
            predicted_mask = probabilities[class_name] > 0.5
            target_mask = targets[class_name]
            original_mask = segments[class_name]
            intersection += int(np.logical_and(predicted_mask, target_mask).sum())
            union += int(np.logical_or(predicted_mask, target_mask).sum())
            original_intersection += int(
                np.logical_and(original_mask, target_mask).sum()
            )
            original_union += int(
                np.logical_or(original_mask, target_mask).sum()
            )
        confusion_matrix += build_multiclass_confusion_matrix(
            probabilities,
            targets,
        )

    if union == 0:
        raise ValueError("Cannot compute full-resolution validation IoU: union is zero")
    if original_union == 0:
        raise ValueError(
            "Cannot compute initial-segmentation IoU: union is zero"
        )
    return {
        "intersection": intersection,
        "union": union,
        "original_intersection": original_intersection,
        "original_union": original_union,
        "confusion_matrix": confusion_matrix,
        "image_ids": sorted(samples_by_image),
        "class_image_pairs": len(samples),
    }
