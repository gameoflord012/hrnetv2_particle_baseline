"""Export COCO images and either ground-truth or predicted masks as FSS pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from data import CLASSES as CLASS_IDS, CocoSource, ParticleDataset
from model import HRNetW32Seg
from config import TRAIN as TRAIN_CONFIG
from train import restore_prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/hrnetw32_gpu320"))
    parser.add_argument("--annotations", type=Path, help="Override the saved COCO JSON path")
    parser.add_argument("--images", type=Path, help="Override the saved image directory")
    parser.add_argument("--output", type=Path, help="FSS output directory")
    parser.add_argument(
        "--ground-truth",
        action="store_true",
        help="Export existing COCO annotation masks without loading or running a model",
    )
    args = parser.parse_args()

    config = {}
    if not args.ground_truth:
        config = json.loads((args.run / "config.json").read_text())
    annotations = args.annotations or config.get("annotations", TRAIN_CONFIG["annotations"])
    images = args.images or config.get("images", TRAIN_CONFIG["images"])
    verified_background = config.get("verified_background", TRAIN_CONFIG["verified_background"])
    print(f"COCO annotations: {annotations}")
    print(f"COCO images: {images}")
    source = CocoSource(
        annotations,
        images,
        verified_background,
    )
    checkpoint = None
    dataset = None
    model = None
    device = None
    if not args.ground_truth:
        checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
        if checkpoint["size"] != config["size"]:
            raise ValueError("Checkpoint size does not match saved run configuration")
        dataset = ParticleDataset(source, size=config["size"], augment=False)
        torch.set_num_threads(2)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = HRNetW32Seg(4, imagenet_pretrained=False)
        model.load_state_dict(checkpoint["model"])
        model.to(device).eval()

    output = args.output or (
        Path("images/fss_export") if args.ground_truth else args.run / "fss_export"
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}; choose a new --output")
    output.mkdir(parents=True, exist_ok=True)
    class_dirs = {
        class_name: output / class_name
        for class_name in CLASS_IDS
    }
    for folder in class_dirs.values():
        folder.mkdir(exist_ok=True)

    if args.ground_truth:
        for index, image_id in enumerate(source.image_ids):
            labels = source.semantic_mask(image_id)
            with Image.open(source.img_files[image_id]) as source_image:
                original = source_image.convert("RGB")
            stem = f"{image_id:012d}"
            for class_name, class_id in CLASS_IDS.items():
                folder = class_dirs[class_name]
                original.save(folder / f"{stem}.jpg", format="JPEG", quality=95)
                mask = (labels == class_id).astype(np.uint8) * 255
                Image.fromarray(mask).save(folder / f"{stem}.png")
            if (index + 1) % 25 == 0 or index + 1 == len(source.image_ids):
                print(f"Exported {index + 1}/{len(source.image_ids)} COCO images")
        print(f"Exported COCO ground-truth masks to {output} (no model used)")
    else:
        with torch.inference_mode():
            for index, image_id in enumerate(source.image_ids):
                x, _, _ = dataset[index]
                prediction = model(x.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()
                source_path = source.img_files[image_id]
                with Image.open(source_path) as source_image:
                    original = source_image.convert("RGB")
                prediction = restore_prediction(prediction, original.size, dataset.size)
                stem = f"{image_id:012d}"
                for class_name, class_id in CLASS_IDS.items():
                    folder = class_dirs[class_name]
                    original.save(folder / f"{stem}.jpg", format="JPEG", quality=95)
                    mask = (prediction == class_id).astype(np.uint8) * 255
                    Image.fromarray(mask).save(folder / f"{stem}.png")
                if (index + 1) % 25 == 0 or index + 1 == len(dataset):
                    print(f"Exported {index + 1}/{len(dataset)} COCO images")
        print(f"Exported best checkpoint (epoch {checkpoint['epoch']}) to {output}")


if __name__ == "__main__":
    main()
