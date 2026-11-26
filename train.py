"""Paper-guided HRNetV2-W32 semantic segmentation experiment with COCO annotations.

Not an exact reproduction of Xi et al. (2024): ImageNet initialization,
640-square letterboxing and train-only augmentation are documented adaptations.
"""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image

from data import CocoSource, ParticleDataset
from model import HRNetW32Seg
from config import parse_args
from early_stopping import EarlyStopping

CLASSES = ["Background", "Brush", "Burr", "Cast"]


def restore_prediction(pred, original_size, input_size):
    """Undo square letterboxing and restore a class mask to original image size."""
    width, height = original_size
    scale = min(input_size / width, input_size / height)
    resized_w = max(1, round(width * scale))
    resized_h = max(1, round(height * scale))
    left = (input_size - resized_w) // 2
    top = (input_size - resized_h) // 2
    # Crop by image geometry; ignored-label pixels can also be real conflicts.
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
    # None is read-only mode for exporting historical runs, including val_n configs.
    if val_percent is not None and not 0 < val_percent < 100:
        raise ValueError("val_percent must be between 0 and 100")
    val_n = math.ceil(len(source.image_ids) * val_percent / 100) if val_percent is not None else None
    fn = output_dir / "split.json"
    if fn.exists():
        result = json.loads(fn.read_text())
        train, val = result["train"], result["val"]
        if (result.get("annotation_sha256") != source.fingerprint
                or not train or not val or set(train) & set(val)
                or len(set(train + val)) != len(train + val)
                or set(train + val) != set(source.image_ids)):
            raise ValueError("Split does not match this COCO dataset; use a new --out directory")
        if val_percent is not None and (
                len(val) != val_n or
                ("val_percent" in result and result["val_percent"] != val_percent)):
            raise ValueError("Saved split uses a different validation percentage; use a new --out directory")
        return train, val
    if val_percent is None:
        raise FileNotFoundError("Saved validation split is required")
    ids = list(source.image_ids)
    if val_n < 1 or len(ids) < val_n + 2:
        raise ValueError(f"Not enough labeled images for {val_n} validation images")
    np.random.default_rng(seed).shuffle(ids)
    train, val = sorted(ids[val_n:]), sorted(ids[:val_n])
    fn.write_text(json.dumps({"train": train, "val": val, "seed": seed,
                              "val_percent": val_percent,
                              "annotation_sha256": source.fingerprint}, indent=2))
    return train, val


def accumulate_confmat(cm, logits, target):
    pred = torch.argmax(logits, dim=1)
    valid = target != 255
    pred = pred[valid].long()
    gt = target[valid].long()
    if gt.numel():
        cm += torch.bincount(gt * 4 + pred, minlength=16).view(4, 4).cpu()
    return cm


def summarize(cm):
    cm = cm.to(torch.float64)
    tp = torch.diag(cm)
    gt_sum = cm.sum(1)
    pred_sum = cm.sum(0)
    union = gt_sum + pred_sum - tp
    iou = [float(tp[i] / union[i]) if union[i] else None for i in range(4)]
    pa = [float(tp[i] / gt_sum[i]) if gt_sum[i] else None for i in range(4)]
    def mean_defined(xs):
        vals = [v for v in xs if v is not None]
        return float(np.mean(vals)) if vals else None
    return {
        "iou": dict(zip(CLASSES, iou)),
        "pa": dict(zip(CLASSES, pa)),
        "foreground_miou": mean_defined(iou[1:]),
        "foreground_mpa": mean_defined(pa[1:]),
        "confusion_matrix": cm.int().tolist(),
    }


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    cm = torch.zeros((4, 4), dtype=torch.int64)
    losses = []
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(float(F.cross_entropy(logits, y, ignore_index=255)))
        accumulate_confmat(cm, logits, y)
    result = summarize(cm)
    result["val_ce"] = float(np.mean(losses))
    return result


@torch.no_grad()
def save_preview(model, dataset, device, path, index=0):
    import PIL.ImageDraw
    if not len(dataset):
        return
    if dataset.augment:
        raise ValueError("Preview requires an unaugmented dataset")
    model.eval()
    x, gt, stem = dataset[index]
    with torch.no_grad():
        pred = model(x.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()
    with Image.open(dataset.img_files[stem]) as source:
        original = source.convert("RGB")
    pred = restore_prediction(pred, original.size, dataset.size)
    gt = dataset.source.semantic_mask(stem)
    palette = np.array([[30,30,30],[32,164,122],[221,101,97],[95,124,225],[130,130,130]], dtype=np.uint8)
    def colorize(a):
        v = a.copy(); v[v==255] = 4
        return Image.fromarray(palette[v], "RGB")
    a = original; b = colorize(gt); c = colorize(pred)
    w,h = a.size
    canvas = Image.new("RGB", (3*w, h+54), "white")
    for i,im in enumerate((a,b,c)):
        canvas.paste(im,(i*w,54))
    d = PIL.ImageDraw.Draw(canvas)
    for i,t in enumerate((f"Input {stem}: {dataset.img_files[stem].name}","Ground truth", "Prediction")):
        d.text((i*w+8,5),t, fill="black")
    for i, name in enumerate(("Background", "Brush", "Burr", "Cast", "Ignore")):
        left = 8 + i * 110
        d.rectangle((left, 29, left+12, 41), fill=tuple(palette[i]))
        d.text((left+17, 28), name, fill="black")
    canvas.save(path)
    return canvas


def save_validation_previews(model, dataset, device, output_dir, epoch=None):
    """Save every validation original at native resolution, plus an overview."""
    output_dir = Path(output_dir)
    folder = output_dir / "validation_previews"
    folder.mkdir(parents=True, exist_ok=True)
    thumbnails, records = [], []
    for index, image_id in enumerate(dataset.image_ids):
        name = f"{image_id:06d}_comparison.png"
        canvas = save_preview(model, dataset, device, folder / name, index=index)
        if index == 0:
            canvas.save(output_dir / "best_preview.png")
        canvas.thumbnail((960, 380))
        thumbnails.append(canvas)
        records.append({"image_id": image_id, "source": str(dataset.img_files[image_id]),
                        "comparison": name})
    if thumbnails:
        overview = Image.new("RGB", (max(im.width for im in thumbnails),
                                     sum(im.height for im in thumbnails)), "white")
        top = 0
        for im in thumbnails:
            overview.paste(im, (0, top))
            top += im.height
        overview.save(folder / "overview.jpg", quality=92)
    (folder / "index.json").write_text(json.dumps(records, indent=2))
    (folder / "checkpoint.json").write_text(json.dumps({
        "checkpoint": "best.pt", "epoch": epoch,
        "size": dataset.size, "count": len(dataset),
    }, indent=2))


def main():
    # Load training options and prepare a reproducible run directory.
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)

    # Use a CUDA GPU when available; otherwise train on the CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Load the COCO annotations and split image IDs into training and validation sets.
    source = CocoSource(args.annotations, args.images, args.verified_background)
    print(f"COCO: {len(source.image_ids)} segmented images; skipped {source.skipped} unannotated images")
    train_ids, val_ids = make_split(source, args.out, args.seed, args.val_percent)
    print(f"Originals: train={len(train_ids)} | val={len(val_ids)} | validation contains NO augmented samples")

    # Apply augmentation only to training data; keep validation data unchanged.
    train_ds = ParticleDataset(source, train_ids, args.size, augment=True)
    val_ds = ParticleDataset(source, val_ids, args.size, augment=False)

    # Prevent reporting misleading macro-metrics when a foreground class is absent.
    present = set()
    for j in range(len(val_ds)):
        _, mask, _ = val_ds[j]
        present.update(int(v) for v in torch.unique(mask) if int(v) in (1,2,3))
    if present != {1,2,3}:
        raise ValueError(f"Validation set is missing foreground classes {sorted({1,2,3} - present)}. Edit {args.out / 'split.json'} and rerun.")

    # Validate one image at a time without shuffling the validation set.
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.workers)

    # Build the segmentation model and move it to the selected device.
    model = HRNetW32Seg(4, imagenet_pretrained=args.init=="imagenet").to(device)

    # Verify that the full output has the correct shape before training.
    with torch.no_grad():
        logits = model(torch.zeros((1,3,args.size,args.size),device=device))
        assert logits.shape == (1,4,args.size,args.size), logits.shape
    print("Model smoke test passed:",tuple(logits.shape))

    # Save the run configuration and initialize best-score and early-stopping tracking.
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    best = -float("inf")
    best_epoch = None
    stop_reason = "max_epochs"
    stopper = EarlyStopping(args.patience, args.min_delta)
    print(f"Early stopping: patience={args.patience}, min_delta={args.min_delta}, stage=unfreeze (0 patience = disabled)")
    history_path = args.out / "history.csv"
    with history_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","stage","train_ce","val_ce","foreground_miou","foreground_mpa","early_stop_wait"])
        epoch_global = 0

        # Train in two stages: first freeze the encoder, then fine-tune the full model.
        for stage, n_epochs, bs in (("freeze", args.freeze_epochs, args.freeze_batch_size),
                                    ("unfreeze", args.unfreeze_epochs, args.unfreeze_batch_size)):
            model.freeze_encoder(stage == "freeze")
            optim = torch.optim.Adam([w for w in model.parameters() if w.requires_grad],lr=args.lr)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="min", factor=args.scheduler_factor, patience=args.scheduler_patience)
            train_loader = DataLoader(train_ds,batch_size=bs,shuffle=True,
                                      num_workers=args.workers,drop_last=False)
            for _ in range(n_epochs):
                epoch_global += 1
                model.train()
                if stage == "freeze":
                    model.encoder.eval()
                losses = []

                # Run forward and backward passes for each training batch.
                for batch_i,(x,y,_) in enumerate(train_loader):
                    if args.max_train_batches and batch_i >= args.max_train_batches:
                        break
                    x,y = x.to(device),y.to(device)
                    optim.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = F.cross_entropy(logits,y,ignore_index=255)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite loss; check that training masks contain valid labeled pixels")
                    loss.backward()
                    optim.step()
                    losses.append(loss.item())

                # Evaluate the model, update the learning-rate scheduler, and check early stopping.
                scores = validate(model,val_loader,device)
                scheduler.step(scores["val_ce"])
                miou = scores["foreground_miou"]
                should_stop = stopper.update(miou, stage)
                writer.writerow([epoch_global,stage,np.mean(losses),scores["val_ce"],miou,scores["foreground_mpa"],stopper.bad_epochs]);f.flush()
                print(f"epoch={epoch_global:03d} {stage:8s} CE={np.mean(losses):.4f} val_FG_mIoU={miou} early_stop_wait={stopper.bad_epochs}/{args.patience if args.patience else 'disabled'}")

                # Save a checkpoint and validation previews whenever foreground mIoU improves.
                if miou is not None and miou > best:
                    best = miou
                    best_epoch = epoch_global
                    torch.save({"model":model.state_dict(),"epoch":epoch_global,
                                "scores":scores,"init":args.init,"size":args.size},args.out / "best.pt")
                    (args.out / "best_metrics.json").write_text(json.dumps(scores,indent=2))
                    save_validation_previews(model, val_ds, device, args.out, epoch=epoch_global)
                if should_stop:
                    stop_reason = "early_stopping"
                    print(f"Early stopping: {stopper.bad_epochs} unfreeze epochs without a gain > {args.min_delta}; best epoch={best_epoch}, best mIoU={best:.6f}")
                    break

    # Write a compact summary of the completed training run.
    summary = {"stop_reason": stop_reason, "epochs_completed": epoch_global,
               "best_epoch": best_epoch, "best_foreground_miou": best,
               "patience": args.patience, "min_delta": args.min_delta,
               "early_stop_wait": stopper.bad_epochs}
    (args.out / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved outputs to",args.out)


if __name__ == "__main__":
    main()
