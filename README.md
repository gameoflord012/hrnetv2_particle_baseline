# Small-Data Semantic Segmentation of Automotive Contamination Particles Using HRNetV2-W32 and Stochastic Online Augmentation

**Authors:** Nguyễn Đức Mạnh, Nguyễn Hoàng Nguyên  
**Affiliation:** Vietnamese-German University (VGU), Binh Duong, Vietnam

---

## Abstract

This repository provides the implementation and multi-backbone benchmark for **semantic segmentation of micro-scale automotive contamination particles** (burrs, curled machining chips, cast-surface fragments, and slender abrasive brush filaments) captured on 120 μm optical filter membranes under limited labeled data.

We adopt **HRNetV2-W32** with a lightweight **single-layer 1×1 linear head** (962 head parameters; 29.31M total) coupled with a **stochastic online data augmentation pipeline** that chains randomized photometric and geometric transformations on the fly. Evaluated across **11 methods** on a 90/23 train/validation split, **HRNetV2-W32 (Linear Head)** achieves the highest global **Particle IoU (87.55%)**, **Dice (93.36%)**, **Recall (94.49%)**, and **2-class mIoU (93.39%)** at real-time speed (**37.4 FPS**) and minimal inference memory (**140 MiB**), outperforming classical thresholding baselines, heavier HRNet decoders, conventional encoder-decoder CNNs, and modern higher-capacity Vision Transformer / ConvNet architectures.

> **Data Availability:** Raw microscopy images and binary masks are proprietary industrial inspection data and are intentionally excluded from this repository (see `.gitignore`). Datasets are available from the corresponding author on reasonable request.

**Keywords:** particle cleanliness analysis, semantic segmentation, HRNetV2-W32, small-data deep learning, wear debris morphology, transfer learning

### Key Contributions
- **High-resolution particle segmentation backbone:** Adopts `HRNetV2-W32` to preserve fine micro-scale boundaries (burr tips, curled chip openings, thin brush filaments) without heavy multi-stage decoders.
- **Stochastic online data augmentation:** Combines randomized photometric and geometric transformations on the fly, roughly halving the train-validation generalization gap (`+10.08%` → `+4.58%`) and lifting validation Particle IoU by `+2.12 pp` on only 90 training images.
- **Comprehensive 11-model benchmark:** Systematically evaluates accuracy, GFLOPs, GPU latency/FPS, and Peak VRAM across 3 HRNetV2 heads, 3 conventional CNNs, 3 modern high-capacity architectures, and 2 classical image-processing pipelines.

---

## Method Overview

### 1. HRNetV2-W32 Architecture & Lightweight Linear Head

`HRNetV2-W32` maintains a high-resolution representation stream at output stride 4 (`OS4`) while continuously exchanging multi-scale context with parallel lower-resolution branches (`OS8`, `OS16`, `OS32`; channel widths `32, 64, 128, 256`). All four streams are bilinearly upsampled to `OS4`, concatenated into a `480`-channel representation, and projected directly to 2 class logits (`Background`, `Particle`) via a single `1×1` convolution followed by `×4` bilinear upsampling:

```mermaid
flowchart LR
    IN["Input Image<br/>3 × H × W"] --> ENC["HRNetV2-W32 Encoder<br/>(Parallel Multi-Scale Streams)"]
    ENC --> S1["OS4 (32 ch)<br/>×1"]
    ENC --> S2["OS8 (64 ch)<br/>×2 bilinear"]
    ENC --> S3["OS16 (128 ch)<br/>×4 bilinear"]
    ENC --> S4["OS32 (256 ch)<br/>×8 bilinear"]
    S1 & S2 & S3 & S4 --> CAT["Concat<br/>480 × H/4 × W/4"]
    CAT --> HEAD["Conv2d 1×1<br/>(480 → 2, 962 params)"]
    HEAD --> UP["×4 Bilinear Upsampling<br/>+ argmax → Mask (H × W)"]
```

Three HRNetV2-W32 head variants are implemented and compared:
- `hrnet_w32_linear` (**29.31M** params): Single `1×1` conv (`480 → 2`, 962 head params) + `×4` bilinear upsampling (**primary model**).
- `hrnet_w32` (**29.54M** params): Standard 2-layer `FCNHead` (`Conv1×1(480→480) + BN + ReLU + Dropout2d(0.1) + Conv1×1(480→2)`).
- `hrnet_w32_ocr` (**32.94M** params): Object-Contextual Representations (`OCR`) attention head with auxiliary supervision (`0.4 × L_aux`).

### 2. Stochastic Online Data Augmentation

Each of the 90 training images is paired with **8 freshly sampled augmented variants per epoch** (`9×` multiplier → **810 samples/epoch**):

```mermaid
flowchart LR
    A["Original Frame<br/>(RGB + Binary Mask)"] --> B["Photometric Ops (RGB only, p=0.5 each)<br/>Brightness · Contrast · Color · Sharpness · Gamma"]
    B --> C["Lossless Geometry (RGB + Mask)<br/>90° Rotations · H/V-Flip (p=0.5)"]
    C --> D["Affine Warp (RGB + Mask, p=0.8 each)<br/>Rotate ±45° · Scale 0.5–2.0× · Shift ±20%"]
    D --> E["Aspect-Preserving Letterbox (320×320)<br/>Border: RGB=(0,0,0), Mask=ignore(255)"]
```

---

## Experimental Results

All deep learning models were trained end-to-end (unfrozen) on a single **NVIDIA GeForce RTX 5070 Ti (12 GB VRAM)** using the identical **90/23** train/validation split, `320×320` aspect-preserving letterbox input, `Adam` (`LR = 5e-5`), `batch_size = 6`, Cross-Entropy (`ignore_index = 255`), and early stopping (`patience = 15` on validation Particle IoU).

### 1. HRNetV2-W32 Segmentation Head Comparison (Table 4)

| HRNetV2-W32 Variant | Params | Part. IoU | Dice | Prec. | Recall | mIoU | GFLOPs | Infer (FPS) | Peak VRAM Inf / Tr (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HRNetV2-W32 (Linear)** | **29.31M** | **87.55%** | **93.36%** | 92.27% | **94.49%** | **93.39%** | **32.22** | 26.7 ms (37.4) | **140 / 2,401** |
| HRNetV2-W32 (FCN Head) | 29.54M | 87.53% | 93.35% | **93.07%** | 93.63% | 93.38% | 35.17 | **26.3 ms (38.0)** | 154 / 2,615 |
| HRNetV2-W32 + OCR | 32.94M | 87.35% | 93.25% | 92.94% | 93.56% | 93.29% | 74.43 | 27.7 ms (36.1) | 227 / 3,488 |

### 2. Comparison with CNN Architectures & Classical Baselines (Table 5)

| Model | Params | Part. IoU | Dice | Prec. | Recall | mIoU | GFLOPs | Infer (FPS) | Peak VRAM Inf / Tr (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HRNetV2-W32 (Linear)** | 29.31M | **87.55%** | **93.36%** | 92.27% | **94.49%** | **93.39%** | 32.22 | 26.7 ms (37.4) | **140** / 2,401 |
| U-Net (ResNet-50) | 32.52M | 87.32% | 93.23% | **93.36%** | 93.10% | 93.27% | 33.26 | 6.4 ms (155.7) | 194 / 2,043 |
| DeepLabV3+ (ResNet-50) | 26.68M | 86.85% | 92.96% | 92.01% | 93.93% | 93.02% | **28.57** | **4.9 ms (204.5)** | 156 / **1,828** |
| PSPNet (ResNet-50) | 29.81M | 81.54% | 89.83% | 89.06% | 90.62% | 90.18% | 84.71 | 8.1 ms (123.7) | 267 / 2,972 |
| K-Means 7-Step | 0.00M | 34.64% | 51.45% | 39.32% | 74.43% | 63.34% | — | 8.5 ms (117.9) | — |
| Otsu + Morphology | 0.00M | 33.79% | 50.51% | 37.39% | 77.81% | 62.57% | — | 2.2 ms (453.2) | — |

- Classical thresholding pipelines (`Otsu + Morphology`, `K-Means 7-Step`) work on uniformly illuminated frames (up to ~89–90% IoU) but collapse to **33.79%–34.64%** global Particle IoU due to false-positive leakage onto darkened filter mesh grids under uneven lighting.
- Among CNNs, `HRNetV2-W32 (Linear Head)` achieves the highest Particle IoU, Dice, Recall, and 2-class mIoU with the lowest inference VRAM (**140 MiB**).

### 3. Comparison with Modern Higher-Capacity Architectures (Table 6)

| Model | Params | Part. IoU | Dice | Prec. | Recall | mIoU | GFLOPs | Infer (FPS) | Peak VRAM Inf / Tr (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HRNetV2-W32 (Linear)** | **29.31M** | **87.55%** | **93.36%** | 92.27% | **94.49%** | **93.39%** | **32.22** | 26.7 ms (37.4) | **140 / 2,401** |
| UPerNet (Swin-Base) | 96.88M | 87.00% | 93.05% | **92.88%** | 93.21% | 93.10% | 108.46 | 22.2 ms (45.1) | 521 / 4,834 |
| SegFormer-B4 | 61.37M | 86.61% | 92.83% | 92.41% | 93.25% | 92.89% | 41.50 | 27.1 ms (36.9) | 318 / 4,256 |
| UPerNet (ConvNeXt-Base) | 97.70M | 85.34% | 92.09% | 91.19% | 93.01% | 92.21% | 104.49 | **12.8 ms (77.9)** | 519 / 4,712 |

- Scaling to 2.1×–3.3× larger modern architectures (`61.4M–97.7M` params) does not outperform `HRNetV2-W32 (Linear Head)` in this small-data regime while requiring **2.27×–3.72×** more inference VRAM and **~2×** more training VRAM.

### 4. Controlled 50-Epoch Overfitting Ablation (Table 7)

Controlled ablation on `HRNetV2-W32 (Linear Head)` (`90/23` split, `810` samples/epoch, 50 epochs, no early stopping) comparing deterministic `Fixed Aug` vs. stochastic `Online Aug`:

| Aug Mode | Best Val IoU (ep) | Dice | mIoU | Train Clean @ Best | Gap @ Best | Final Val IoU (ep 50) | Gap @ Final | Min → Final Val CE (Drift) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Fixed Aug (`fixed9`) | 85.56% (24) | 92.22% | 92.33% | 95.64% | +10.08% | 85.25% | +10.91% | `0.0219 (ep 5) → 0.0299 (+0.0080)` |
| **Online Aug (`random`)** | **87.68% (25)** | **93.43%** | **93.46%** | 92.26% | **+4.58%** | **87.52%** | **+5.83%** | **`0.0183 (ep 27) → 0.0193 (+0.0010)`** |

<p align="center">
  <img src="docs/figures/fig11_overfit_ablation.png" alt="50-epoch overfitting ablation curves" width="90%" />
  <br />
  <em>Controlled 50-epoch overfitting ablation on HRNetV2-W32 (Linear Head): Clean Train vs. Validation CE loss and Particle IoU for Fixed Aug (red) vs. Online Aug (blue).</em>
</p>

### 5. Error Analysis & Limitations

Remaining segmentation errors occur primarily in three cases:
1. **Slender wire-like filaments:** Minor contour offset, edge thickening, or missed tips due to `320×320` input downsampling and `OS4 ×4` bilinear upsampling.
2. **Crossing-fiber junctions:** Slight false-positive bleeding at acute intersections and merged connected components under semantic segmentation.
3. **Rare membrane artifacts:** Isolated false positives on out-of-focus dark stains or non-target colored flakes underrepresented in the 90 training images.

Future work focuses on higher-resolution inference / dedicated boundary-refinement post-stages and expanding dataset diversity across filter membranes and lighting conditions.

---

## Repository Structure

```text
hrnetv2_particle_baseline/
├── config.py                    # Global training defaults & CLI parser
├── data.py                      # BinaryMaskSource, letterboxing, fixed9 & stochastic online augmentation
├── models/                      # Modular model registry (BaseSegModel)
│   ├── hrnet_w32_linear/        # HRNetV2-W32 + 1x1 Linear Head (primary model)
│   ├── hrnet_w32/               # HRNetV2-W32 + FCNHead
│   ├── hrnet_w32_ocr/           # HRNetV2-W32 + OCR attention head
│   ├── unet_resnet50/           # U-Net (ResNet-50)
│   ├── deeplabv3plus_resnet50/  # DeepLabV3+ (ResNet-50)
│   ├── pspnet/                  # PSPNet (ResNet-50, OS=8)
│   ├── segformer_b4/            # SegFormer-B4 (MiT-B4)
│   ├── upernet_swin_base/       # UPerNet (Swin-Base)
│   ├── upernet_convnext_base/   # UPerNet (ConvNeXt-Base)
│   ├── kmeans_classical/        # 7-step classical K-Means pipeline
│   └── otsu_classical/          # Otsu thresholding + morphology
├── train/
│   ├── train.py                 # Training loop, direct GFLOPs & Peak VRAM tracking, AMP & grad-accum
│   ├── benchmark.py             # Multi-model benchmark runner + combined report generator
│   └── benchmark_overfit.py     # Controlled fixed9 vs. random overfitting ablation
├── preview/
│   ├── metrics.py               # Metrics, validation preview & binary mask exporter
│   └── report.py                # Per-model REPORT.md and combined BENCHMARK_REPORT.md generator
└── docs/
    └── figures/                 # Non-image quantitative training curves
```

---

## Quickstart

### 1. Environment Setup

Requires Python 3.10–3.12 and a CUDA-enabled NVIDIA GPU.

```bash
python -m venv .venv-gpu
# Windows PowerShell: .\.venv-gpu\Scripts\Activate.ps1
# Linux / macOS:      source .venv-gpu/bin/activate

python -m pip install --upgrade pip
# Install PyTorch matching your CUDA version (e.g., cu124 or cu128 for RTX 50-series)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Verify installation with the unit test suite:
```bash
python -m unittest discover -v
```

### 2. Dataset Layout

Place your local RGB microscopy images and matching binary PNG masks (`0 = Background`, `255 = Particle`, identical filename stems) in:
```text
images/
├── <sample_id>.jpg
└── binary_masks/
    └── <sample_id>.png
```

### 3. Training & Benchmarking

**Train the primary model (`HRNetV2-W32 Linear Head`):**
```bash
python -u train/train.py --model hrnet_w32_linear --out runs/hrnet_w32_linear \
  --size 320 --batch-size 6 --epochs 200 --lr 5e-5 --patience 15 \
  --scheduler-patience 5 --scheduler-factor 0.5
```

**Run the full 11-model benchmark** *(automatically records GFLOPs, Inference/Training Peak VRAM, latency/FPS, validation previews, per-model `REPORT.md`, and combined `BENCHMARK_REPORT.md`)*:
```bash
python -u train/benchmark.py --out runs/benchmark_all11_320_b6 \
  --size 320 --batch-size 6 --epochs 200 --lr 5e-5 --patience 15 \
  --scheduler-patience 5 --scheduler-factor 0.5 --skip-existing
```

*(For low-VRAM GPUs such as 4 GB VRAM, pass `--batch-size 2 --grad-accum 2 --amp`.)*

**Run the 50-epoch overfitting ablation (`fixed9` vs. `random`):**
```bash
python -u train/benchmark_overfit.py --model hrnet_w32_linear \
  --out runs/benchmark_overfit_hrnet_linear --size 320 --batch-size 6 --epochs 50 --lr 5e-5
```

**Re-export validation previews & binary masks from a saved checkpoint:**
```bash
python preview/metrics.py --run runs/benchmark_all11_320_b6/hrnet_w32_linear
```

---

## Citation

If you find this work or code useful in your research, please cite:

```bibtex
@article{nguyen2026hrnetv2_particles,
  title   = {Small-Data Semantic Segmentation of Automotive Contamination Particles Using HRNetV2-W32 and Stochastic Online Augmentation},
  author  = {Nguyen, Duc Manh and Nguyen, Hoang Nguyen},
  journal = {The International Journal of Advanced Manufacturing Technology (manuscript)},
  year    = {2026}
}
```
