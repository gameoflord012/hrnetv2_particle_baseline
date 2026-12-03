"""Validation metrics, preview rendering, and standalone validation export."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import (
    BACKGROUND_VALUE,
    BinaryMaskSource,
    CLASSES,
    IGNORE_INDEX,
    NUM_CLASSES,
    PARTICLE_VALUE,
    ParticleDataset,
)
from models import build_model
from train.split_utils import make_split as make_id_split

CLASS_VALUES = (BACKGROUND_VALUE, PARTICLE_VALUE)


def accumulate_confmat(cm, preds_or_logits, target):
    pred = torch.argmax(preds_or_logits, dim=1) if preds_or_logits.ndim == 4 else preds_or_logits
    valid = target != IGNORE_INDEX
    pred = pred[valid].long()
    gt = target[valid].long()
    if gt.numel():
        cm += torch.bincount(
            gt * NUM_CLASSES + pred,
            minlength=NUM_CLASSES * NUM_CLASSES,
        ).view(NUM_CLASSES, NUM_CLASSES).cpu()
    return cm


def summarize(cm):
    cm = cm.to(torch.float64)
    tp = torch.diag(cm)
    gt_sum = cm.sum(1)
    pred_sum = cm.sum(0)
    union = gt_sum + pred_sum - tp
    iou = [float(tp[i] / union[i]) if union[i] else None for i in range(NUM_CLASSES)]
    pa = [float(tp[i] / gt_sum[i]) if gt_sum[i] else None for i in range(NUM_CLASSES)]

    def mean_defined(xs):
        vals = [v for v in xs if v is not None]
        return float(np.mean(vals)) if vals else None

    tn, fp = float(cm[0, 0]), float(cm[0, 1])
    fn, tp_fg = float(cm[1, 0]), float(cm[1, 1])
    precision = float(tp_fg / (tp_fg + fp)) if (tp_fg + fp) else None
    dice = float(2.0 * tp_fg / (2.0 * tp_fg + fp + fn)) if (2.0 * tp_fg + fp + fn) else None

    return {
        "class_values": dict(zip(CLASSES, CLASS_VALUES)),
        "iou": dict(zip(CLASSES, iou)),
        "pa": dict(zip(CLASSES, pa)),
        "particle_iou": iou[1],
        "particle_pa": pa[1],
        "particle_precision": precision,
        "particle_dice": dice,
        "miou": mean_defined(iou),
        "mpa": mean_defined(pa),
        "confusion_matrix": cm.int().tolist(),
    }


def prediction_to_binary_mask(pred) -> np.ndarray:
    """Convert predicted class indices (0=Background, 1=Particle) to 0/255 mask."""
    return (np.asarray(pred) == 1).astype(np.uint8) * PARTICLE_VALUE


@torch.no_grad()
def save_preview(model, dataset, device, path, index=0, mask_path=None):
    from train.train import restore_prediction
    if not len(dataset):
        return
    if dataset.augment:
        raise ValueError("Preview requires an unaugmented dataset")
    model.eval()
    x, _, stem = dataset[index]
    pred = model.predict(model(x.unsqueeze(0).to(device)))[0].cpu().numpy()
    with Image.open(dataset.img_files[stem]) as source:
        original = source.convert("RGB")
    pred = restore_prediction(pred, original.size, dataset.size)
    pred_binary = prediction_to_binary_mask(pred)
    gt_binary = dataset.source.binary_mask(stem)
    if mask_path is not None:
        Image.fromarray(pred_binary, mode="L").save(mask_path)

    a = original
    b = Image.fromarray(gt_binary, mode="L").convert("RGB")
    c = Image.fromarray(pred_binary, mode="L").convert("RGB")
    w, h = a.size
    canvas = Image.new("RGB", (3 * w, h + 54), "white")
    for i, im in enumerate((a, b, c)):
        canvas.paste(im, (i * w, 54))
    d = ImageDraw.Draw(canvas)
    for i, t in enumerate((f"Input {stem}: {dataset.img_files[stem].name}", "Ground truth", "Prediction")):
        d.text((i * w + 8, 5), t, fill="black")
    legend = (
        (f"Background ({BACKGROUND_VALUE})", (0, 0, 0)),
        (f"Particle ({PARTICLE_VALUE})", (255, 255, 255)),
    )
    for i, (name, color) in enumerate(legend):
        left = 8 + i * 160
        d.rectangle((left, 29, left + 12, 41), fill=color, outline="black")
        d.text((left + 17, 28), name, fill="black")
    canvas.save(path)
    return canvas


def save_validation_previews(model, dataset, device, output_dir, epoch=None):
    """Save every validation original at native resolution, plus 0/255 mask and overview."""
    output_dir = Path(output_dir)
    folder = output_dir / "validation_previews"
    folder.mkdir(parents=True, exist_ok=True)
    thumbnails, records = [], []
    for index, image_id in enumerate(dataset.image_ids):
        name = f"{image_id}_comparison.png"
        mask_name = f"{image_id}_mask.png"
        canvas = save_preview(
            model,
            dataset,
            device,
            folder / name,
            index=index,
            mask_path=folder / mask_name,
        )
        if index == 0:
            canvas.save(output_dir / "best_preview.png")
        canvas.thumbnail((960, 380))
        thumbnails.append(canvas)
        records.append({
            "image_id": image_id,
            "source": str(dataset.img_files[image_id]),
            "comparison": name,
            "mask": mask_name,
        })
    if thumbnails:
        overview = Image.new(
            "RGB",
            (max(im.width for im in thumbnails), sum(im.height for im in thumbnails)),
            "white",
        )
        top = 0
        for im in thumbnails:
            overview.paste(im, (0, top))
            top += im.height
        overview.save(folder / "overview.jpg", quality=92)
    (folder / "index.json").write_text(json.dumps(records, indent=2))
    (folder / "checkpoint.json").write_text(json.dumps({
        "checkpoint": "best.pt",
        "epoch": epoch,
        "size": dataset.size,
        "count": len(dataset),
        "classes": dict(zip(CLASSES, CLASS_VALUES)),
    }, indent=2))


def export_validation(run: Path, images: Path | None = None, masks: Path | None = None):
    """Export comparisons and 0/255 masks for a saved best checkpoint without retraining."""
    run = Path(run)
    config = json.loads((run / "config.json").read_text())
    if not (run / "split.json").is_file():
        raise FileNotFoundError("Saved validation split is required; refusing to create a new split")
    source = BinaryMaskSource(
        images or config["images"],
        masks or config["masks"],
    )
    _, val_ids = make_id_split(
        source.image_ids,
        run,
        config["seed"],
        val_percent=None,
        source_fingerprint=source.fingerprint,
        fingerprint_key="masks_sha256",
    )
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["size"] != config["size"]:
        raise ValueError("Checkpoint size does not match saved run configuration")
    dataset = ParticleDataset(source, val_ids, size=config["size"], augment=False)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = checkpoint.get("model_name") or config.get("model", "hrnet_w32")
    model = build_model(model_name, NUM_CLASSES, imagenet_pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    save_validation_previews(model, dataset, device, run, epoch=checkpoint["epoch"])
    print(
        f"Exported {len(dataset)} validation comparisons from epoch {checkpoint['epoch']} "
        f"to {run / 'validation_previews'}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Export comparisons and 0/255 masks for the saved best checkpoint without retraining."
    )
    parser.add_argument("--run", type=Path, default=Path("runs/validation_previews"))
    parser.add_argument("--images", type=Path, help="Override relocated image directory")
    parser.add_argument("--masks", type=Path, help="Override relocated binary mask directory")
    args = parser.parse_args()
    export_validation(args.run, images=args.images, masks=args.masks)


if __name__ == "__main__":
    main()
