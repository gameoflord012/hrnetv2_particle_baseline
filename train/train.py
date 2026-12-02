"""Paper-guided HRNetV2-W32 binary semantic segmentation with PNG binary masks.

Classes:
- 0: Background (mask pixel value 0)
- 1: Particle (mask pixel value 255)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import (
    BACKGROUND_VALUE,
    BinaryMaskSource,
    IGNORE_INDEX,
    NUM_CLASSES,
    PARTICLE_VALUE,
    ParticleDataset,
)
from config import parse_args
from preview.metrics import accumulate_confmat, save_validation_previews, summarize
from train.early_stopping import EarlyStopping
from train.model import HRNetW32Seg
from train.split_utils import make_split as make_id_split

CLASSES = ["Background", "Particle"]
CLASS_VALUES = [BACKGROUND_VALUE, PARTICLE_VALUE]


def restore_prediction(pred, original_size, input_size):
    """Undo square letterboxing and restore a class mask to original image size."""
    width, height = original_size
    scale = min(input_size / width, input_size / height)
    resized_w = max(1, round(width * scale))
    resized_h = max(1, round(height * scale))
    left = (input_size - resized_w) // 2
    top = (input_size - resized_h) // 2
    pred = pred[top:top + resized_h, left:left + resized_w].astype(np.uint8)
    return np.asarray(
        Image.fromarray(pred).resize((width, height), Image.Resampling.NEAREST)
    )


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_split(source, output_dir, seed, val_percent=20.0):
    return make_id_split(
        source.image_ids,
        output_dir,
        seed,
        val_percent,
        source_fingerprint=source.fingerprint,
        fingerprint_key="masks_sha256",
    )


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
    losses = []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(float(F.cross_entropy(logits, y, ignore_index=IGNORE_INDEX)))
        accumulate_confmat(cm, logits, y)
    result = summarize(cm)
    result["val_ce"] = float(np.mean(losses))
    return result


def main():
    # Load training options and prepare a reproducible run directory.
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)

    # Use a CUDA GPU when available; otherwise train on the CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Load binary mask pairs (0=Background, 255=Particle) and split into train/val.
    source = BinaryMaskSource(args.images, args.masks)
    print(f"Dataset: {len(source.image_ids)} image/mask pairs; skipped {source.skipped} unmasked images")
    train_ids, val_ids = make_split(source, args.out, args.seed, args.val_percent)
    print(f"Originals: train={len(train_ids)} | val={len(val_ids)} | validation contains NO augmented samples")

    # Apply augmentation only to training data; keep validation data unchanged.
    train_ds = ParticleDataset(source, train_ids, args.size, augment=True)
    val_ds = ParticleDataset(source, val_ids, args.size, augment=False)

    # Ensure both Background (0) and Particle (255 -> index 1) exist in validation.
    present = set()
    for j in range(len(val_ds)):
        _, mask, _ = val_ds[j]
        present.update(int(v) for v in torch.unique(mask) if int(v) in (0, 1))
    if present != {0, 1}:
        missing = [CLASSES[i] for i in sorted({0, 1} - present)]
        raise ValueError(f"Validation set is missing classes {missing}. Edit {args.out / 'split.json'} and rerun.")

    # Validate one image at a time without shuffling the validation set.
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.workers)

    # Build the 2-class segmentation model and move it to the selected device.
    model = HRNetW32Seg(NUM_CLASSES).to(device)

    # Verify that the full output has the correct shape before training.
    with torch.no_grad():
        logits = model(torch.zeros((1, 3, args.size, args.size), device=device))
        assert logits.shape == (1, NUM_CLASSES, args.size, args.size), logits.shape
    print("Model smoke test passed:", tuple(logits.shape))

    # Save the run configuration and initialize best-score tracking.
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    best = -float("inf")
    best_epoch = None
    stop_reason = "max_epochs"
    stopper = EarlyStopping(args.patience, args.min_delta)
    print(f"Early stopping: patience={args.patience}, min_delta={args.min_delta}, stage=freeze (0 patience = disabled)")
    history_path = args.out / "history.csv"
    with history_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "stage",
            "train_ce",
            "val_ce",
            "particle_iou",
            "particle_pa",
            "miou",
            "mpa",
            "early_stop_wait",
        ])
        model.freeze_encoder(True)
        optim = torch.optim.Adam([w for w in model.parameters() if w.requires_grad], lr=args.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim,
            mode="min",
            factor=args.scheduler_factor,
            patience=args.scheduler_patience,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            drop_last=False,
        )

        for epoch_global in range(1, args.epochs + 1):
            model.train()
            model.encoder.eval()
            losses = []

            # Run forward and backward passes for each training batch.
            for batch_i, (x, y, _) in enumerate(train_loader):
                if args.max_train_batches and batch_i >= args.max_train_batches:
                    break
                x, y = x.to(device), y.to(device)
                optim.zero_grad(set_to_none=True)
                logits = model(x)
                loss = F.cross_entropy(logits, y, ignore_index=IGNORE_INDEX)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss; check that training masks contain valid labeled pixels")
                loss.backward()
                optim.step()
                losses.append(loss.item())

            # Evaluate the model and update the learning-rate scheduler.
            scores = validate(model, val_loader, device)
            scheduler.step(scores["val_ce"])
            particle_iou = scores["particle_iou"]
            should_stop = stopper.update(particle_iou)
            writer.writerow([
                epoch_global,
                "freeze",
                np.mean(losses),
                scores["val_ce"],
                particle_iou,
                scores["particle_pa"],
                scores["miou"],
                scores["mpa"],
                stopper.bad_epochs,
            ])
            f.flush()
            print(
                f"epoch={epoch_global:03d} freeze CE={np.mean(losses):.4f} "
                f"val_Particle_IoU={particle_iou} val_mIoU={scores['miou']} "
                f"early_stop_wait={stopper.bad_epochs}/{args.patience if args.patience else 'disabled'}"
            )

            # Save a checkpoint and validation previews whenever Particle IoU improves.
            if particle_iou is not None and particle_iou > best:
                best = particle_iou
                best_epoch = epoch_global
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch_global,
                    "scores": scores,
                    "init": "imagenet",
                    "size": args.size,
                    "num_classes": NUM_CLASSES,
                    "classes": CLASSES,
                    "class_values": CLASS_VALUES,
                }, args.out / "best.pt")
                (args.out / "best_metrics.json").write_text(json.dumps(scores, indent=2))
                save_validation_previews(model, val_ds, device, args.out, epoch=epoch_global)
            if should_stop:
                stop_reason = "early_stopping"
                print(
                    f"Early stopping: {stopper.bad_epochs} freeze epochs without a gain > {args.min_delta}; "
                    f"best epoch={best_epoch}, best Particle IoU={best:.6f}"
                )
                break

    # Write a compact summary of the completed training run.
    summary = {
        "stop_reason": stop_reason,
        "epochs_completed": epoch_global,
        "best_epoch": best_epoch,
        "best_particle_iou": best,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "early_stop_wait": stopper.bad_epochs,
    }
    (args.out / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved outputs to", args.out)


if __name__ == "__main__":
    main()
