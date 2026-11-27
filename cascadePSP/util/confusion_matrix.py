import json
import math
from pathlib import Path

import numpy as np

# TODO: get class name from folder name
CLASS_NAMES = ("Background", "Brush", "Burr", "Cast")
FOREGROUND_CLASSES = CLASS_NAMES[1:]


def combine_class_probabilities(probabilities, threshold=0.5):
    if set(probabilities) != set(FOREGROUND_CLASSES):
        raise ValueError(f"Probabilities must contain exactly {FOREGROUND_CLASSES}")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and between 0 and 1")

    probability_maps = np.stack(
        [np.asarray(probabilities[name]) for name in FOREGROUND_CLASSES]
    )
    if probability_maps.ndim != 3:
        raise ValueError("Each class must have a 2D probability mask")
    if not np.isfinite(probability_maps).all():
        raise ValueError("Probability masks must contain only finite values")
    if ((probability_maps < 0) | (probability_maps > 1)).any():
        raise ValueError("Probability masks must be between 0 and 1")

    max_probability = probability_maps.max(axis=0)
    predicted = probability_maps.argmax(axis=0).astype(np.uint8) + 1
    predicted[max_probability <= threshold] = 0
    return predicted


def combine_class_masks(masks):
    if set(masks) != set(FOREGROUND_CLASSES):
        raise ValueError(f"Masks must contain exactly {FOREGROUND_CLASSES}")
    target_maps = np.stack(
        [np.asarray(masks[name]) > 0.5 for name in FOREGROUND_CLASSES]
    )
    if target_maps.ndim != 3:
        raise ValueError("Each class must have a 2D target mask")
    overlaps = target_maps.sum(axis=0) > 1
    if overlaps.any():
        raise ValueError(f"Ground-truth class masks overlap at {int(overlaps.sum())} pixels")

    target = np.zeros(target_maps.shape[1:], dtype=np.int64)
    for class_index, target_map in enumerate(target_maps, start=1):
        target[target_map] = class_index
    return target


def build_multiclass_confusion_matrix(probabilities, targets, threshold=0.5):
    if set(targets) != set(FOREGROUND_CLASSES):
        raise ValueError(f"Targets must contain exactly {FOREGROUND_CLASSES}")
    predicted = combine_class_probabilities(probabilities, threshold)
    target = combine_class_masks(targets)
    if target.shape != predicted.shape:
        raise ValueError("Each class must have matching 2D probability and target masks")

    return np.bincount(
        (target.ravel() * len(CLASS_NAMES) + predicted.ravel()),
        minlength=len(CLASS_NAMES) ** 2,
    ).reshape(len(CLASS_NAMES), len(CLASS_NAMES))


def save_validation_confusion_matrix(
    matrix,
    output_dir,
    best_iteration,
    best_iou,
    validation_image_ids,
    validation_class_image_pairs,
    checkpoint_path=None,
):
    if best_iteration is None:
        raise ValueError("No best validation iteration was recorded")
    if not math.isfinite(best_iou):
        raise ValueError("Best full-resolution validation IoU must be finite")
    if checkpoint_path is not None:
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(f"Best checkpoint not found: {checkpoint_path}")
        checkpoint_name = str(checkpoint_path)
    else:
        checkpoint_name = None

    matrix = np.asarray(matrix)
    if matrix.shape != (len(CLASS_NAMES), len(CLASS_NAMES)):
        raise ValueError("Confusion matrix has an unexpected shape")
    if not np.issubdtype(matrix.dtype, np.integer) or (matrix < 0).any():
        raise ValueError("Confusion matrix must contain nonnegative integer counts")
    if not validation_image_ids or validation_class_image_pairs <= 0:
        raise ValueError("Validation metadata must describe a nonempty split")

    row_totals = matrix.sum(axis=1)
    row_percent = [
        [
            round(float(value) * 100 / int(row_total), 2)
            if row_total
            else None
            for value in row
        ]
        for row, row_total in zip(matrix, row_totals)
    ]
    report = {
        "checkpoint": checkpoint_name,
        "best_validation_iteration": best_iteration,
        "best_validation_iou_full_resolution": best_iou,
        "validation_image_ids": sorted(validation_image_ids),
        "validation_class_image_pairs": validation_class_image_pairs,
        "classes": list(CLASS_NAMES),
        "rows": "ground_truth",
        "columns": "prediction",
        "output_resolution": "original image resolution",
        "inference_method": "single full-resolution input per image and class",
        "prediction_rule": (
            "Choose the foreground class with the highest probability when it is "
            "greater than 0.5; otherwise predict Background."
        ),
        "counts": matrix.tolist(),
        "row_percent": row_percent,
        "total_pixels": int(matrix.sum()),
    }
    output_path = Path(output_dir) / "confusion_matrix.json"
    output_path.write_text(json.dumps(report, indent=2))
    print("Saved 4-class validation confusion matrix:", output_path)
    print("Confusion matrix rows=ground truth, columns=prediction:")
    print(matrix)
