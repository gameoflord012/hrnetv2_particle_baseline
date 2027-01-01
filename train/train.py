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
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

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
    infer_ms = []
    use_cuda = device.type == "cuda"
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        if use_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        outputs = model(x)
        preds = model.predict(outputs)
        if use_cuda:
            torch.cuda.synchronize(device)
        infer_ms.append((time.perf_counter() - t0) * 1000.0 / max(1, x.shape[0]))
        losses.append(float(model.compute_val_loss(outputs, y, ignore_index=IGNORE_INDEX)))
        accumulate_confmat(cm, preds, y)
    result = summarize(cm)
    result["val_ce"] = float(np.mean(losses))
    avg_ms = float(np.mean(infer_ms)) if infer_ms else None
    result["avg_infer_ms"] = avg_ms
    result["fps"] = (1000.0 / avg_ms) if avg_ms and avg_ms > 0 else None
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
    train_ds = ParticleDataset(source, train_ids, args.size, augment=True, aug_mode=args.aug_mode)
    val_ds = ParticleDataset(source, val_ids, args.size, augment=False)
    train_clean_loader = (
        DataLoader(
            ParticleDataset(source, train_ids, args.size, augment=False),
            batch_size=1,
            shuffle=False,
            num_workers=args.workers,
        )
        if args.eval_train_clean
        else None
    )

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
    model.freeze_encoder(args.freeze_encoder)
    stage_name = "freeze" if args.freeze_encoder else "unfreeze"
    total_params, trainable_params = model.count_parameters()
    meta = MODEL_META.get(args.model, {"display_name": args.model, "family": "Segmentation Model"})

    # Verify output shape and directly measure inference Peak VRAM (b=1) and forward GFLOPs.
    use_cuda = device.type == "cuda"
    gflops = None
    peak_vram_infer_mb = 0.0 if total_params == 0 else None
    peak_vram_train_mb = 0.0 if total_params == 0 else None
    model.eval()
    if use_cuda and total_params > 0:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        sample_x = torch.zeros((1, 3, args.size, args.size), device=device)
        sample_out = model(sample_x)
        sample_pred = model.predict(sample_out)
        assert sample_pred.shape == (1, args.size, args.size), sample_pred.shape
        if use_cuda and total_params > 0:
            torch.cuda.synchronize(device)
            peak_vram_infer_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
        if total_params > 0:
            try:
                with FlopCounterMode(display=False) as fc:
                    _ = model(sample_x)
                gflops = round(float(fc.get_total_flops()) / 1e9, 3)
            except Exception as exc:
                print(f"[Warn] Failed to count GFLOPs for {args.model}: {exc}")
        del sample_x, sample_out, sample_pred

    # Save the run configuration and initialize best-score tracking.
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    best = -float("inf")
    best_epoch = None
    best_infer_ms = None
    best_fps = None
    best_train_clean_iou = None
    best_overfit_gap = None
    final_val_iou = None
    final_train_clean_iou = None
    final_overfit_gap = None
    stop_reason = "max_epochs"
    stopper = EarlyStopping(args.patience, args.min_delta)
    wait_limit = str(args.patience) if args.patience else "off"
    total_epochs = model.resolve_epochs(args.epochs)
    print(
        f"[Init] model={args.model} ({total_params/1e6:.2f}M, train={trainable_params/1e6:.2f}M, {stage_name}, aug={args.aug_mode}) | "
        f"device={device} | data={len(source.image_ids)} (train={len(train_ids)}, val={len(val_ids)}) | "
        f"size={args.size} | batch={args.batch_size} | epochs={total_epochs} | patience={wait_limit}"
    )

    if use_cuda and total_params > 0:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    train_start = time.perf_counter()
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
            "epoch_sec",
            "avg_infer_ms",
            "train_clean_ce",
            "train_clean_iou",
            "overfit_gap",
        ])
        trainable_weights = [w for w in model.parameters() if w.requires_grad]
        optim = torch.optim.Adam(trainable_weights, lr=args.lr) if trainable_weights else None
        use_amp = bool(args.amp) and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
        scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optim,
                mode="min",
                factor=args.scheduler_factor,
                patience=args.scheduler_patience,
            )
            if optim is not None
            else None
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            drop_last=args.batch_size > 1 and len(train_ds) > args.batch_size,
        )

        for epoch_global in range(1, total_epochs + 1):
            epoch_start = time.perf_counter()
            train_ce = model.train_epoch(
                train_loader,
                source,
                train_ids,
                device,
                optim,
                ignore_index=IGNORE_INDEX,
                max_batches=args.max_train_batches,
                amp=args.amp,
                grad_accum=args.grad_accum,
                scaler=scaler,
            )

            # Evaluate the model and update the learning-rate scheduler.
            scores = validate(model, val_loader, device)
            train_clean_ce = None
            train_clean_iou = None
            overfit_gap = None
            if train_clean_loader is not None:
                tc_scores = validate(model, train_clean_loader, device)
                train_clean_ce = tc_scores["val_ce"]
                train_clean_iou = tc_scores["particle_iou"]
                if train_clean_iou is not None and scores["particle_iou"] is not None:
                    overfit_gap = train_clean_iou - scores["particle_iou"]
            epoch_sec = time.perf_counter() - epoch_start
            if scheduler is not None:
                scheduler.step(scores["val_ce"])
            particle_iou = scores["particle_iou"]
            final_val_iou = particle_iou
            final_train_clean_iou = train_clean_iou
            final_overfit_gap = overfit_gap
            should_stop = stopper.update(particle_iou)
            lr_now = optim.param_groups[0]["lr"] if optim is not None else 0.0
            writer.writerow([
                epoch_global,
                stage_name,
                train_ce,
                scores["val_ce"],
                particle_iou,
                scores["particle_pa"],
                scores["miou"],
                scores["mpa"],
                stopper.bad_epochs,
                round(epoch_sec, 3),
                round(scores["avg_infer_ms"], 3) if scores["avg_infer_ms"] is not None else "",
                round(train_clean_ce, 6) if train_clean_ce is not None else "",
                round(train_clean_iou, 6) if train_clean_iou is not None else "",
                round(overfit_gap, 6) if overfit_gap is not None else "",
            ])
            f.flush()

            # Save a checkpoint and validation previews whenever Particle IoU improves.
            is_best = particle_iou is not None and particle_iou > best
            if is_best:
                best = particle_iou
                best_epoch = epoch_global
                best_infer_ms = scores["avg_infer_ms"]
                best_fps = scores["fps"]
                best_train_clean_iou = train_clean_iou
                best_overfit_gap = overfit_gap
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
            infer_str = f"{scores['avg_infer_ms']:.1f}ms" if scores["avg_infer_ms"] is not None else "n/a"
            tc_str = (
                f" | tcIoU={train_clean_iou:.4f} | gap={overfit_gap:+.4f}"
                if train_clean_iou is not None and overfit_gap is not None
                else ""
            )
            mark = " *" if is_best else ""
            print(
                f"[{epoch_global:03d}/{total_epochs:03d}] "
                f"loss={train_ce:.4f} | val_loss={scores['val_ce']:.4f} | "
                f"pIoU={p_iou_str} | mIoU={miou_str}{tc_str} | "
                f"lr={lr_now:.1e} | t={epoch_sec:.1f}s | infer={infer_str} | "
                f"wait={stopper.bad_epochs}/{wait_limit}{mark}"
            )
            if should_stop:
                stop_reason = "early_stopping"
                print(f"[Stop] Early stopping at epoch {epoch_global} (best={best_epoch}, pIoU={best:.4f})")
                break

    train_time_sec = time.perf_counter() - train_start
    avg_epoch_sec = train_time_sec / max(1, epoch_global)
    if use_cuda and total_params > 0:
        torch.cuda.synchronize(device)
        peak_vram_train_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)

    # Write a compact summary and standalone Markdown report for this run.
    summary = {
        "model": args.model,
        "display_name": meta["display_name"],
        "family": meta["family"],
        "aug_mode": args.aug_mode,
        "amp": bool(args.amp),
        "grad_accum": int(args.grad_accum),
        "stop_reason": stop_reason,
        "epochs_completed": epoch_global,
        "best_epoch": best_epoch,
        "best_particle_iou": best,
        "final_particle_iou": final_val_iou,
        "val_drop_after_best": (best - final_val_iou) if (final_val_iou is not None and best > -float("inf")) else None,
        "best_train_clean_iou": best_train_clean_iou,
        "best_overfit_gap": best_overfit_gap,
        "final_train_clean_iou": final_train_clean_iou,
        "final_overfit_gap": final_overfit_gap,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "gflops": gflops,
        "peak_vram_infer_mb": peak_vram_infer_mb,
        "peak_vram_train_mb": peak_vram_train_mb,
        "train_time_sec": round(train_time_sec, 2),
        "avg_epoch_sec": round(avg_epoch_sec, 2),
        "avg_infer_ms": round(best_infer_ms, 3) if best_infer_ms is not None else None,
        "fps": round(best_fps, 2) if best_fps is not None else None,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "early_stop_wait": stopper.bad_epochs,
    }
    (args.out / "training_summary.json").write_text(json.dumps(summary, indent=2))
    report_path = generate_run_report(args.out)
    infer_done = f"{best_infer_ms:.1f}ms ({best_fps:.1f} FPS)" if best_infer_ms is not None and best_fps is not None else "n/a"
    vram_done = (
        f"{peak_vram_infer_mb:.0f}/{peak_vram_train_mb:.0f} MiB"
        if peak_vram_infer_mb is not None and peak_vram_train_mb is not None
        else "n/a"
    )
    gflops_done = f"{gflops:.2f}" if gflops is not None else "n/a"
    print(
        f"[Done] best_epoch={best_epoch} | best_pIoU={best:.4f} | gflops={gflops_done} | "
        f"vram(inf/tr)={vram_done} | time={train_time_sec:.1f}s ({avg_epoch_sec:.1f}s/ep) | "
        f"infer={infer_done} | report={report_path}"
    )


if __name__ == "__main__":
    main()
