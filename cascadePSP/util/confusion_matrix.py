import json
from pathlib import Path

import numpy as np
import torch


CLASS_NAMES = ("Background", "Brush", "Burr", "Cast")
FOREGROUND_CLASSES = CLASS_NAMES[1:]


def build_multiclass_confusion_matrix(probabilities, targets, threshold=0.5):
    if set(probabilities) != set(FOREGROUND_CLASSES):
        raise ValueError(f"Probabilities must contain exactly {FOREGROUND_CLASSES}")
    if set(targets) != set(FOREGROUND_CLASSES):
        raise ValueError(f"Targets must contain exactly {FOREGROUND_CLASSES}")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and between 0 and 1")

    probability_maps = np.stack(
        [np.asarray(probabilities[name]) for name in FOREGROUND_CLASSES]
    )
    target_maps = np.stack(
        [np.asarray(targets[name]) > 0.5 for name in FOREGROUND_CLASSES]
    )
    if probability_maps.ndim != 3 or target_maps.shape != probability_maps.shape:
        raise ValueError("Each class must have matching 2D probability and target masks")
    if not np.isfinite(probability_maps).all():
        raise ValueError("Probability masks must contain only finite values")
    if ((probability_maps < 0) | (probability_maps > 1)).any():
        raise ValueError("Probability masks must be between 0 and 1")

    overlaps = target_maps.sum(axis=0) > 1
    if overlaps.any():
        raise ValueError(f"Ground-truth class masks overlap at {int(overlaps.sum())} pixels")

    max_probability = probability_maps.max(axis=0)
    predicted = probability_maps.argmax(axis=0).astype(np.int64) + 1
    predicted[max_probability <= threshold] = 0

    target = np.zeros(target_maps.shape[1:], dtype=np.int64)
    for class_index, target_map in enumerate(target_maps, start=1):
        target[target_map] = class_index

    return np.bincount(
        (target.ravel() * len(CLASS_NAMES) + predicted.ravel()),
        minlength=len(CLASS_NAMES) ** 2,
    ).reshape(len(CLASS_NAMES), len(CLASS_NAMES))


@torch.no_grad()
def save_validation_confusion_matrix(
    model,
    loader,
    dataset,
    output_dir,
    best_iteration,
    best_iou,
    checkpoint_path=None,
    best_state_dict=None,
):
    if best_iteration is None:
        raise ValueError("No best validation iteration was recorded")
    if checkpoint_path is not None:
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(f"Best checkpoint not found: {checkpoint_path}")
        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        checkpoint_name = str(checkpoint_path)
    elif best_state_dict is not None:
        state_dict = best_state_dict
        checkpoint_name = "best model kept in memory (logging disabled)"
    else:
        raise ValueError("A best checkpoint or its in-memory state is required")

    model.load_state_dict(state_dict)
    model.eval()
    device = next(model.parameters()).device
    probabilities = {}
    targets = {}
    sample_index = 0
    for im, seg, gt in loader:
        images = model(im.to(device), seg.to(device))
        for batch_index in range(len(im)):
            class_name, image_id = dataset.sample_ids[sample_index].split("/", 1)
            if class_name in probabilities.setdefault(image_id, {}):
                raise ValueError(
                    f"Duplicate validation pair for {class_name}/{image_id}"
                )
            probabilities[image_id][class_name] = (
                images["pred_224"][batch_index, 0].cpu().numpy()
            )
            targets.setdefault(image_id, {})[class_name] = (
                gt[batch_index, 0].numpy() > 0.5
            )
            sample_index += 1
    if sample_index != len(dataset):
        raise ValueError(
            f"Validation loader returned {sample_index} samples for dataset of {len(dataset)}"
        )

    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    image_ids = sorted(probabilities)
    if not image_ids or image_ids != sorted(targets):
        raise ValueError("Validation predictions and targets have different image IDs")
    for image_id in image_ids:
        if set(probabilities[image_id]) != set(FOREGROUND_CLASSES):
            raise ValueError(f"Validation predictions are incomplete for image {image_id}")
        if set(targets[image_id]) != set(FOREGROUND_CLASSES):
            raise ValueError(f"Validation targets are incomplete for image {image_id}")
        matrix += build_multiclass_confusion_matrix(
            probabilities[image_id],
            targets[image_id],
        )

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
        "best_validation_iou_224": best_iou,
        "validation_image_ids": image_ids,
        "validation_class_image_pairs": len(dataset),
        "classes": list(CLASS_NAMES),
        "rows": "ground_truth",
        "columns": "prediction",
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
