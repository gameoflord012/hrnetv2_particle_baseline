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
from models import MODEL_META, build_model
from preview.metrics import accumulate_confmat, save_validation_previews, summarize
from preview.report import generate_run_report
from train.early_stopping import EarlyStopping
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
        outputs = model(x)
        losses.append(float(model.compute_val_loss(outputs, y, ignore_index=IGNORE_INDEX)))
        accumulate_confmat(cm, model.predict(outputs), y)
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

    # Load binary mask pairs (0=Background, 255=Particle) and split into train/val.
    source = BinaryMaskSource(args.images, args.masks)
    train_ids, val_ids = make_split(source, args.out, args.seed, args.val_percent)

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

    # Build the selected 2-class segmentation model and move it to the selected device.
    model = build_model(args.model, NUM_CLASSES).to(device)
    model.freeze_encoder(True)
    total_params, trainable_params = model.count_parameters()
    meta = MODEL_META.get(args.model, {"display_name": args.model, "family": "Segmentation Model"})

    # Verify that the decoded prediction has the correct spatial shape before training.
    with torch.no_grad():
        sample_out = model(torch.zeros((1, 3, args.size, args.size), device=device))
        sample_pred = model.predict(sample_out)
        assert sample_pred.shape == (1, args.size, args.size), sample_pred.shape

    # Save the run configuration and initialize best-score tracking.
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    best = -float("inf")
    best_epoch = None
    stop_reason = "max_epochs"
    stopper = EarlyStopping(args.patience, args.min_delta)
    wait_limit = str(args.patience) if args.patience else "off"
    print(
        f"[Init] model={args.model} ({total_params/1e6:.2f}M, train={trainable_params/1e6:.2f}M) | "
        f"device={device} | data={len(source.image_ids)} (train={len(train_ids)}, val={len(val_ids)}) | "
        f"size={args.size} | batch={args.batch_size} | epochs={args.epochs} | patience={wait_limit}"
    )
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
                outputs = model(x)
                loss = model.compute_loss(outputs, y, ignore_index=IGNORE_INDEX)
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
            train_ce = float(np.mean(losses))
            lr_now = optim.param_groups[0]["lr"]
            writer.writerow([
                epoch_global,
                "freeze",
                train_ce,
                scores["val_ce"],
                particle_iou,
                scores["particle_pa"],
                scores["miou"],
                scores["mpa"],
                stopper.bad_epochs,
            ])
            f.flush()

            # Save a checkpoint and validation previews whenever Particle IoU improves.
            is_best = particle_iou is not None and particle_iou > best
            if is_best:
                best = particle_iou
                best_epoch = epoch_global
                torch.save({
                    "model_name": args.model,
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

            p_iou_str = f"{particle_iou:.4f}" if particle_iou is not None else "n/a"
            miou_str = f"{scores['miou']:.4f}" if scores["miou"] is not None else "n/a"
            mark = " *" if is_best else ""
            print(
                f"[{epoch_global:03d}/{args.epochs:03d}] "
                f"loss={train_ce:.4f} | val_loss={scores['val_ce']:.4f} | "
                f"pIoU={p_iou_str} | mIoU={miou_str} | "
                f"lr={lr_now:.1e} | wait={stopper.bad_epochs}/{wait_limit}{mark}"
            )
            if should_stop:
                stop_reason = "early_stopping"
                print(f"[Stop] Early stopping at epoch {epoch_global} (best={best_epoch}, pIoU={best:.4f})")
                break

    # Write a compact summary and standalone Markdown report for this run.
    summary = {
        "model": args.model,
        "display_name": meta["display_name"],
        "family": meta["family"],
        "stop_reason": stop_reason,
        "epochs_completed": epoch_global,
        "best_epoch": best_epoch,
        "best_particle_iou": best,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "early_stop_wait": stopper.bad_epochs,
    }
    (args.out / "training_summary.json").write_text(json.dumps(summary, indent=2))
    report_path = generate_run_report(args.out)
    print(f"[Done] best_epoch={best_epoch} | best_pIoU={best:.4f} | report={report_path}")


if __name__ == "__main__":
    main()
