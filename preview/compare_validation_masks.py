import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch


ROOT = Path(__file__).resolve().parent.parent
CASCADE_ROOT = ROOT / "cascadePSP"
sys.path.insert(0, str(CASCADE_ROOT))

from dataset.fss_refinement_dataset import FSSRefinementDataset
from models.psp.pspnet import PSPNet
from util.confusion_matrix import (
    CLASS_NAMES,
    FOREGROUND_CLASSES,
    combine_class_masks,
    combine_class_probabilities,
)
from util.full_resolution_evaluation import predict_full_resolution


COLORS = np.array(
    [[30, 30, 30], [32, 164, 122], [221, 101, 97], [95, 124, 225]],
    dtype=np.uint8,
)


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def normalize_image_id(image_id):
    image_id = str(image_id)
    return image_id.zfill(12) if image_id.isdigit() else image_id


def colorize_mask(labels):
    return Image.fromarray(COLORS[np.asarray(labels, dtype=np.uint8)])


def save_label_mask(labels, path):
    labels = np.asarray(labels, dtype=np.uint8)
    image = Image.new("P", (labels.shape[1], labels.shape[0]))
    image.putdata(labels.ravel().tolist())
    image.putpalette(COLORS.ravel().tolist() + [0] * (768 - COLORS.size))
    image.save(path)


def make_comparison(input_image, ground_truth, hrnet, cascade):
    panel_names = ("Input", "Ground truth", "HRNet", "CascadePSP")
    panel_images = (
        input_image,
        colorize_mask(ground_truth),
        colorize_mask(hrnet),
        colorize_mask(cascade),
    )
    width, height = input_image.size
    if any(image.size != (width, height) for image in panel_images):
        raise ValueError("Comparison panels must have matching full-image dimensions")
    header_height = 30
    legend_height = 30
    canvas = Image.new(
        "RGB",
        (width * len(panel_images), header_height + height + legend_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for index, (name, image) in enumerate(zip(panel_names, panel_images)):
        left = index * width
        draw.text((left + 8, 8), name, fill="black")
        canvas.paste(image, (left, header_height))

    legend_y = header_height + height + 8
    for index, name in enumerate(CLASS_NAMES):
        left = 8 + index * 130
        draw.rectangle((left, legend_y, left + 12, legend_y + 12),
                       fill=tuple(COLORS[index]))
        draw.text((left + 18, legend_y - 1), name, fill="black")
    return canvas


def load_model(checkpoint_path, device):
    model = PSPNet(
        sizes=(1, 2, 3, 6),
        psp_size=2048,
        deep_features_size=1024,
        backend="resnet50",
        pretrained=False,
    )
    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    state_dict = {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate side-by-side validation masks for HRNet and CascadePSP."
    )
    parser.add_argument(
        "--hrnet-run",
        type=Path,
        default=Path("runs/hrnetw32_freeze_80_20_2026-11-27"),
    )
    parser.add_argument(
        "--cascade-run",
        type=Path,
        default=Path(
            "runs/cascadePSP/"
            "coco_refinement_hrnetw32_freeze_80_20_2026-11-27_12-06-37"
        ),
    )
    parser.add_argument("--ground-truth", type=Path, default=Path("images/fss_export"))
    parser.add_argument("--hrnet-segment", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/validation_preview"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    hrnet_run = resolve_path(args.hrnet_run)
    cascade_run = resolve_path(args.cascade_run)
    ground_truth_root = resolve_path(args.ground_truth)
    hrnet_segment_root = resolve_path(
        args.hrnet_segment or (hrnet_run / "fss_export")
    )
    hrnet_split = json.loads((hrnet_run / "split.json").read_text())
    cascade_split = json.loads((cascade_run / "split.json").read_text())
    hrnet_val_ids = {
        normalize_image_id(image_id) for image_id in hrnet_split["val"]
    }
    cascade_val_ids = {
        normalize_image_id(image_id) for image_id in cascade_split["val"]
    }
    if hrnet_val_ids != cascade_val_ids:
        raise ValueError(
            "HRNet and CascadePSP validation IDs differ: "
            f"HRNet-only={sorted(hrnet_val_ids - cascade_val_ids)}, "
            f"Cascade-only={sorted(cascade_val_ids - hrnet_val_ids)}"
        )

    source_dataset = FSSRefinementDataset(
        ground_truth_root,
        hrnet_segment_root,
        augment=False,
    )
    validation_pair_ids = [
        sample_id
        for sample_id in source_dataset.sample_ids
        if normalize_image_id(sample_id.split("/", 1)[1]) in cascade_val_ids
    ]
    validation_dataset = FSSRefinementDataset(
        ground_truth_root,
        hrnet_segment_root,
        sample_ids=validation_pair_ids,
        augment=False,
    )
    if len(validation_dataset) != len(cascade_val_ids) * len(FOREGROUND_CLASSES):
        raise ValueError(
            "Validation data must contain exactly one pair per image and foreground class"
        )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
    if device.type == "cpu":
        torch.set_num_threads(2)
    print("Device:", device)

    checkpoint_path = cascade_run / "weights" / "model_best"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"CascadePSP best checkpoint not found: {checkpoint_path}")
    model = load_model(checkpoint_path, device)

    samples_by_image = {}
    for image_path, segment_path, target_path, class_name, image_id in validation_dataset.samples:
        class_samples = samples_by_image.setdefault(image_id, {})
        if class_name in class_samples:
            raise ValueError(f"Duplicate validation pair for {class_name}/{image_id}")
        class_samples[class_name] = (image_path, segment_path, target_path)

    output_root = resolve_path(args.output)
    output_dir = output_root / f"{hrnet_run.name}__vs__{cascade_run.name}"
    output_dir = output_dir.with_name(output_dir.name + "_fullres")
    if output_dir.exists():
        raise FileExistsError(
            f"Comparison output already exists: {output_dir}; choose another --output"
        )
    output_dir.mkdir(parents=True)

    comparisons = []
    ordered_image_ids = sorted(cascade_val_ids)
    for image_index, image_id in enumerate(ordered_image_ids, start=1):
        print(
            f"Processing validation image {image_index}/{len(ordered_image_ids)}: "
            f"{image_id}",
            flush=True,
        )
        class_samples = samples_by_image.get(image_id)
        if class_samples is None or set(class_samples) != set(FOREGROUND_CLASSES):
            raise ValueError(f"Validation pairs are incomplete for image {image_id}")

        with Image.open(class_samples[FOREGROUND_CLASSES[0]][0]) as source:
            input_image = source.convert("RGB")
        input_array = np.asarray(input_image)
        hrnet_masks = {}
        ground_truth_masks = {}
        for class_name in FOREGROUND_CLASSES:
            _, segment_path, target_path = class_samples[class_name]
            with Image.open(segment_path) as source:
                hrnet_masks[class_name] = (
                    np.asarray(source.convert("L")) > 0
                )
            with Image.open(target_path) as source:
                ground_truth_masks[class_name] = (
                    np.asarray(source.convert("L")) > 0
                )
        if any(mask.shape != input_array.shape[:2]
               for mask in (*hrnet_masks.values(), *ground_truth_masks.values())):
            raise ValueError(f"Image and masks have different dimensions for {image_id}")

        cascade_probabilities = predict_full_resolution(
            model,
            input_array,
            hrnet_masks,
            device,
        )
        cascade_labels = combine_class_probabilities(cascade_probabilities)
        hrnet_labels = combine_class_masks(hrnet_masks)
        ground_truth_labels = combine_class_masks(ground_truth_masks)

        image_dir = output_dir / image_id
        image_dir.mkdir()
        input_image.save(image_dir / "input.png")
        save_label_mask(ground_truth_labels, image_dir / "ground_truth.png")
        save_label_mask(hrnet_labels, image_dir / "hrnet.png")
        save_label_mask(cascade_labels, image_dir / "cascade.png")
        comparison = make_comparison(
            input_image,
            ground_truth_labels,
            hrnet_labels,
            cascade_labels,
        )
        comparison.save(image_dir / "comparison.png")
        comparisons.append(comparison)

    thumbnails = []
    for comparison in comparisons:
        thumbnail = comparison.copy()
        thumbnail.thumbnail((1200, 300))
        thumbnails.append(thumbnail)
    overview = Image.new(
        "RGB",
        (1200, sum(image.height for image in thumbnails)),
        "white",
    )
    top = 0
    for thumbnail in thumbnails:
        overview.paste(thumbnail, (0, top))
        top += thumbnail.height
    overview.save(output_dir / "overview.jpg", quality=92)

    index = {
        "hrnet_run": str(hrnet_run),
        "cascade_run": str(cascade_run),
        "cascade_checkpoint": str(checkpoint_path),
        "classes": list(CLASS_NAMES),
        "validation_image_ids": sorted(cascade_val_ids),
        "output_resolution": "original image resolution",
        "inference_method": "single full-resolution input per image and class",
        "prediction_rule": (
            "Select the highest foreground probability when it is greater than 0.5; "
            "otherwise predict Background."
        ),
        "files_per_image": [
            "input.png",
            "ground_truth.png",
            "hrnet.png",
            "cascade.png",
            "comparison.png",
        ],
    }
    (output_dir / "index.json").write_text(json.dumps(index, indent=2))
    print(f"Generated comparisons for {len(comparisons)} validation images:")
    print(output_dir)
    print("Overview:", output_dir / "overview.jpg")


if __name__ == "__main__":
    main()
