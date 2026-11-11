> Windows instructions: [RUN_VI.md](RUN_VI.md). Historical runs and the existing ZIP predate the COCO migration.

# HRNetv2-W32 particle semantic segmentation — Xi et al. (2024) paper-guided adaptation

> NOT the original authors' code, and NOT an exact reproduction. The original paper does not identify the pretraining checkpoint. This starter explicitly chooses ImageNet-pretrained `timm` HRNet-W32 (or random), retains the HRNetv2-W32 architecture, cross-entropy, Adam, 8 augmentation operations, freeze (50 epochs, batch 4), then unfreeze (100 epochs, batch 2).

**Paper**: Xi, Zhang & Li (2024), *Small data-driven semantic segmentation of wear debris in ferrography images*, *Measurement Science and Technology*, DOI https://doi.org/10.1088/1361-6501/ad317f

**Architecture reference**: https://github.com/HRNet/HRNet-Semantic-Segmentation

**Implementation backbone**: https://github.com/huggingface/pytorch-image-models/tree/main/timm/models

## 1. Python / PyTorch environment (WSL2 Ubuntu, NVIDIA GPU)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# First install CUDA-enabled PyTorch from the matching selector: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, 'CUDA:',torch.cuda.is_available())"
python -c "import timm; print(timm.list_models('*hrnet_w32*',pretrained=True))"
```

Install requirements into the Python environment used for training.

## 2. COCO input

Place original images and `instances_default.json` in `images/`.
Use `--annotations <json> --images <image-root>` to override these defaults.
The loader decodes COCO polygons/RLE on demand with pycocotools; no mask PNGs
or conversion scripts are needed. Relative image paths are preferred, with a
basename fallback for flattened exports. Duplicate file references are rejected.

Labels are mapped by category name: Background=0, Brush=1, Burr=2, Cast=3,
ignore=255. Same-class instances are merged; cross-class overlaps are ignored.
Unused categories are allowed, but annotations for unsupported classes fail.
BBox-only annotations fail. Images without annotations are skipped.
By default unlabeled pixels are ignored; use `--verified-background` only after
confirming they are background, as assumed by the training examples below.

## 3. Memory and validation

Only JSON annotations are indexed in RAM. Masks are decoded per image as uint8
and converted to int64 after resizing. No mask cache is retained. Workers default
to 0 to limit RAM copies on Windows.

The current JSON contains 113 images: 64 annotated, 49 skipped. The default split
is 80% train / 20% validation (51/13 for 64 images; 459 augmented train samples).
Split files store COCO image IDs and a JSON checksum. Use a new output directory
for old filename-based splits or changed annotations. Validation must include
all three foreground classes.

## 4. Smoke test, then full training

```bash
# Quick sanity check (two training epochs total)
python train.py --annotations images/instances_default.json --images images --verified-background --out runs/smoke --size 480 --freeze-epochs 1 --unfreeze-epochs 1 --max-train-batches 2

# Main baseline: preserve source geometry using square letterbox padding.
python train.py --annotations images/instances_default.json --images images --verified-background --out runs/hrnetw32_imagenet --size 640 --init imagenet \
  --freeze-epochs 50 --unfreeze-epochs 100 --freeze-batch-size 4 --unfreeze-batch-size 2

# Initialization ablation, same split and training (copy split to keep it identical):
mkdir -p runs/hrnetw32_random
cp runs/hrnetw32_imagenet/split.json runs/hrnetw32_random/split.json
python train.py --annotations images/instances_default.json --images images --verified-background --out runs/hrnetw32_random --size 640 --init random \
  --freeze-epochs 0 --unfreeze-epochs 150
```

For a cleaner pretrained-vs-scratch ablation, also run ImageNet initialization with `--freeze-epochs 0 --unfreeze-epochs 150` so both models receive the same full-fine-tuning schedule.

If CUDA OOM occurs, lower batch sizes first. On a GPU with ~16GB VRAM, 640×640 W32 training memory usage still needs a smoke test; no guarantee.

## 5. Output

```text
runs/hrnetw32_imagenet/
  config.json
  split.json
  history.csv
  best.pt
  best_metrics.json
  best_preview.png
```

### Evaluation
- **IoU per class** = TP/(TP+FP+FN)
- **PA per class** = TP/(TP+FN) = recall
- **Foreground mIoU/mPA** average only Brush, Burr, Cast *when each has valid GT*.
- Chip is unsupported, cannot have a meaningful class score.
- Ignore pixels (255) excluded from confusion matrix and loss.

These are **validation** metrics; do not call the best val checkpoint's score a held-out test result. When stable, run group-aware cross-validation (split before augmentation), or reserve a truly independent labeled test set.

## 6. Difference from paper

| | Xi et al. (2024) | This starter |
|---|---|---|
| Segmentation classes | Binary debris/background | 3 labeled foreground classes + background |
| Original labeled images | 50 | 64 |
| Training images | 450 total after 8 aug methods, 360 train / 90 val | Split 51 train/13 val originals; 51×9=459 train examples; 13 val originals |
| Input | 480×480 | Square padded 640×640; optional 480×480 |
| Backbone initialization | Unspecified | Explicit ImageNet pretrained or random |
| Training | Freeze 50 epochs BS=4 → unfreeze 100 epochs BS=2 | Same plan |
| Optimizer/loss | Adam/cross-entropy | Adam/cross-entropy |
| Hyperparameters not clearly specified | LR, pretrain source | LR=1e-4 proposed |

The code uses PIL transformations to make 8 fixed augmentation variants per original; operation magnitudes are **suggested** and not claimed as exact paper reproduction. Training validation on augmented views of the same original can cause leakage; this starter never augments validation images.

## 7. Caveats

- The paper's reported 91.47% mIoU and 96.48% mPA average **two classes** (background + debris). Here we average only three foreground classes for the primary summary; do not compare them directly.
- ImageNet weights are downloaded once; initialize with `--init random` if download is impossible (then do not use freeze stage as a faithful TL baseline).
- Label ambiguity, incomplete GT, and frequent border-touching components can dominate results.
- The source paper does not establish instance segmentation or 12-class PES classification.
- The trainer has ReduceLROnPlateau enabled (implementation choice). Early stopping defaults to `--patience 20`: stop after 20 consecutive unfreeze epochs without a new best validation foreground mIoU. The freeze stage still runs its configured epochs. Use `--patience 0` to disable early stopping and run the full configured schedule.
- Historical metrics in runs/ are for the previous dataset, not the current COCO annotations.

## Global configuration and stopping

Edit `TRAIN` in `config.py` for all training defaults (data paths, output, image
size, split seed, batches, epochs, learning rate, workers, scheduler and stopping).
CLI flags override these values. `GPU_CHECK` defines smoke-check size/threads;
its data settings and learning rate are shared with TRAIN.
Boolean flags support both `--verified-background` and `--no-verified-background`.
The output `config.json` records effective settings; it is not an input file.

Early stopping monitors validation foreground mIoU during unfreeze only, using
the best freeze score as its initial reference. `patience=20` stops after 20
consecutive unfreeze epochs without a gain strictly greater than `min_delta`
(default 0). Gains are measured from the last qualifying reference; smaller
gains can accumulate. `patience=0` disables stopping. Checkpoint selection always
saves the actual highest mIoU independently of min_delta.
The console and history CSV expose `early_stop_wait`; `training_summary.json`
records completion reason, completed epochs, best epoch and best mIoU.
The LR scheduler separately monitors validation CE.

Set `val_percent` in `config.py` (20.0 = 20% validation, 80% train), or pass
`--val-percent 20`. Validation count is rounded up with ceil; at least two train
images are required. A changed percentage requires a new output directory.
Historical runs retain their saved split when exporting predictions.
