"""Paper-guided HRNetV2-W32 semantic segmentation experiment with COCO annotations.

Not an exact reproduction of Xi et al. (2024): ImageNet initialization,
640-square letterboxing and train-only augmentation are documented adaptations.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image

from data import CocoSource, ParticleDataset
from model import HRNetW32Seg

CLASSES = ["Background", "Brush", "Burr", "Cast"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_split(source, output_dir, seed, val_n=8):
    fn = output_dir / "split.json"
    if fn.exists():
        result = json.loads(fn.read_text())
        train, val = result["train"], result["val"]
        if (result.get("annotation_sha256") != source.fingerprint
                or not train or not val or set(train) & set(val)
                or len(set(train + val)) != len(train + val)
                or set(train + val) != set(source.image_ids)):
            raise ValueError("Split does not match this COCO dataset; use a new --out directory")
        return train, val
    ids = list(source.image_ids)
    if val_n < 1 or len(ids) < val_n + 2:
        raise ValueError(f"Not enough labeled images for {val_n} validation images")
    np.random.default_rng(seed).shuffle(ids)
    train, val = sorted(ids[val_n:]), sorted(ids[:val_n])
    fn.write_text(json.dumps({"train": train, "val": val, "seed": seed,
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


def save_preview(model, dataset, device, path):
    import PIL.ImageDraw
    if not len(dataset):
        return
    if dataset.augment:
        raise ValueError("Preview requires an unaugmented dataset")
    x, gt, stem = dataset[0]
    with torch.no_grad():
        pred = model(x.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy()
    with Image.open(dataset.img_files[stem]) as source:
        original = source.convert("RGB")
    w, h = original.size
    size = dataset.size
    scale = min(size / w, size / h)
    resized_w, resized_h = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - resized_w) // 2, (size - resized_h) // 2
    # Crop by image geometry, not GT values: real conflict pixels also use 255.
    pred = pred[top:top + resized_h, left:left + resized_w].astype(np.uint8)
    pred = np.asarray(Image.fromarray(pred).resize((w, h), Image.Resampling.NEAREST))
    gt = dataset.source.semantic_mask(stem)
    palette = np.array([[30,30,30],[32,164,122],[221,101,97],[95,124,225],[130,130,130]], dtype=np.uint8)
    def colorize(a):
        v = a.copy(); v[v==255] = 4
        return Image.fromarray(palette[v], "RGB")
    a = original; b = colorize(gt); c = colorize(pred)
    w,h = a.size
    canvas = Image.new("RGB", (3*w, h+24), "white")
    for i,im in enumerate((a,b,c)):
        canvas.paste(im,(i*w,24))
    d = PIL.ImageDraw.Draw(canvas)
    for i,t in enumerate((f"Input {stem}","GT (gray=ignore)","Prediction")):
        d.text((i*w+8,5),t, fill="black")
    canvas.save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--annotations", type=Path, default=Path("images/instances_default.json"))
    p.add_argument("--images", type=Path, default=Path("images"))
    p.add_argument("--verified-background", action="store_true",
                   help="Treat unlabeled pixels as background after verifying annotation completeness")
    p.add_argument("--out", type=Path, default=Path("runs/hrnetw32_baseline"))
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-n", type=int, default=8)
    p.add_argument("--init", choices=["imagenet", "random"], default="imagenet")
    p.add_argument("--freeze-epochs", type=int, default=50)
    p.add_argument("--unfreeze-epochs", type=int, default=100)
    p.add_argument("--freeze-batch-size", type=int, default=4)
    p.add_argument("--unfreeze-batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--max-train-batches", type=int, default=0, help="Debug only: limit train batches per epoch; 0 = full dataset")
    p.add_argument("--patience", type=int, default=20, help="Stop after this many consecutive unfreeze epochs without a new best validation foreground mIoU (default: 20); 0 disables early stopping")
    args = p.parse_args()
    if args.init == "random" and args.freeze_epochs > 0:
        raise ValueError("Random initialization should not freeze the backbone: use --freeze-epochs 0 --unfreeze-epochs 150")
    args.out.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    source = CocoSource(args.annotations, args.images, args.verified_background)
    print(f"COCO: {len(source.image_ids)} segmented images; skipped {source.skipped} unannotated images")
    train_ids, val_ids = make_split(source, args.out, args.seed, args.val_n)
    print(f"Originals: train={len(train_ids)} | val={len(val_ids)} | validation contains NO augmented samples")
    train_ds = ParticleDataset(source, train_ids, args.size, augment=True)
    val_ds = ParticleDataset(source, val_ids, args.size, augment=False)
    # Prevent reporting misleading macro-metrics when a foreground class is absent.
    present = set()
    for j in range(len(val_ds)):
        _, mask, _ = val_ds[j]
        present.update(int(v) for v in torch.unique(mask) if int(v) in (1,2,3))
    if present != {1,2,3}:
        raise ValueError(f"Validation set is missing foreground classes {sorted({1,2,3} - present)}. Edit {args.out / 'split.json'} and rerun.")
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.workers)
    model = HRNetW32Seg(4, imagenet_pretrained=args.init=="imagenet").to(device)
    # Verify that the full output has the correct shape before training.
    with torch.no_grad():
        logits = model(torch.zeros((1,3,args.size,args.size),device=device))
        assert logits.shape == (1,4,args.size,args.size), logits.shape
    print("Model smoke test passed:",tuple(logits.shape))
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    best = -float("inf")
    history_path = args.out / "history.csv"
    with history_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","stage","train_ce","val_ce","foreground_miou","foreground_mpa"])
        epoch_global = 0
        for stage, n_epochs, bs in (("freeze", args.freeze_epochs, args.freeze_batch_size),
                                    ("unfreeze", args.unfreeze_epochs, args.unfreeze_batch_size)):
            model.freeze_encoder(stage == "freeze")
            optim = torch.optim.Adam([w for w in model.parameters() if w.requires_grad],lr=args.lr)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="min", factor=0.5, patience=10)
            no_improvement = 0
            train_loader = DataLoader(train_ds,batch_size=bs,shuffle=True,
                                      num_workers=args.workers,drop_last=False)
            for _ in range(n_epochs):
                epoch_global += 1
                model.train()
                if stage == "freeze":
                    model.encoder.eval()
                losses = []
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
                scores = validate(model,val_loader,device)
                scheduler.step(scores["val_ce"])
                miou = scores["foreground_miou"]
                writer.writerow([epoch_global,stage,np.mean(losses),scores["val_ce"],miou,scores["foreground_mpa"]]);f.flush()
                print(f"epoch={epoch_global:03d} {stage:8s} CE={np.mean(losses):.4f} val_FG_mIoU={miou}")
                if miou is not None and miou > best:
                    no_improvement = 0
                    best = miou
                    torch.save({"model":model.state_dict(),"epoch":epoch_global,
                                "scores":scores,"init":args.init,"size":args.size},args.out / "best.pt")
                    (args.out / "best_metrics.json").write_text(json.dumps(scores,indent=2))
                    save_preview(model,val_ds,device,args.out / "best_preview.png")
                else:
                    no_improvement += 1
                if args.patience > 0 and stage == "unfreeze" and no_improvement >= args.patience:
                    print(f"Early stopping after {no_improvement} unfreeze epochs without improvement")
                    break
    print("Saved outputs to",args.out)


if __name__ == "__main__":
    main()
