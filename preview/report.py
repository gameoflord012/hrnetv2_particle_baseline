"""Per-model Markdown report and Q1/Q2 multi-backbone benchmark comparison generator."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import MODEL_META


def _pct(val) -> str:
    return f"{val * 100:.2f}%" if val is not None else "n/a"


def _num(val, fmt=".4f") -> str:
    return format(val, fmt) if val is not None else "n/a"


def _params_m(val) -> str:
    if val is None:
        return "n/a"
    return "0.00M" if val == 0 else f"{val / 1e6:.2f}M"


def _duration(sec) -> str:
    if sec is None:
        return "n/a"
    sec = float(sec)
    if sec < 60.0:
        return f"{sec:.1f}s"
    mins, rem = divmod(sec, 60.0)
    if mins < 60.0:
        return f"{int(mins)}m {rem:04.1f}s"
    hours, mins = divmod(mins, 60.0)
    return f"{int(hours)}h {int(mins):02d}m {rem:04.1f}s"


def _infer_speed(avg_ms, fps) -> str:
    if avg_ms is None:
        return "n/a"
    if fps is None and avg_ms > 0:
        fps = 1000.0 / avg_ms
    return f"{avg_ms:.1f} ms ({fps:.1f} FPS)" if fps is not None else f"{avg_ms:.1f} ms"


def _gflops(val) -> str:
    return f"{val:.2f}" if val is not None else "n/a"


def _vram_pair(infer_mb, train_mb, train_note=None) -> str:
    if infer_mb is None and train_mb is None and not train_note:
        return "n/a"
    inf_str = f"{infer_mb:.0f}" if infer_mb is not None else "n/a"
    tr_str = train_note if train_note else (f"{train_mb:.0f}" if train_mb is not None else "n/a")
    return f"{inf_str} / {tr_str} MiB"


def _resolve_meta(model_key: str, summary: dict) -> dict:
    meta = MODEL_META.get(model_key) or {}
    return {
        "model": model_key,
        "display_name": summary.get("display_name") or meta.get("display_name") or model_key,
        "family": summary.get("family") or meta.get("family") or "Segmentation Model",
        "backbone": meta.get("backbone") or model_key,
    }


def _derived_from_confmat(cm: list[list[int]]) -> dict:
    tn, fp = int(cm[0][0]), int(cm[0][1])
    fn, tp = int(cm[1][0]), int(cm[1][1])
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    bg_total = tn + fp
    fg_total = fn + tp
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": prec,
        "recall": rec,
        "dice": dice,
        "bg_row_pct": (tn / bg_total * 100, fp / bg_total * 100) if bg_total else (0.0, 0.0),
        "fg_row_pct": (fn / fg_total * 100, tp / fg_total * 100) if fg_total else (0.0, 0.0),
    }


def _per_image_native_stats(run_dir: Path, config: dict) -> list[dict]:
    index_path = run_dir / "validation_previews" / "index.json"
    if not index_path.is_file():
        return []
    masks_cfg = config.get("masks")
    if not masks_cfg:
        return []
    masks_root = Path(masks_cfg)
    if not masks_root.is_absolute():
        masks_root = ROOT / masks_root
    if not masks_root.is_dir():
        return []

    records = json.loads(index_path.read_text(encoding="utf-8"))
    rows = []
    for rec in records:
        iid = rec["image_id"]
        mask_name = rec.get("mask")
        if not mask_name:
            continue
        gt_path = masks_root / f"{iid}.png"
        pred_path = run_dir / "validation_previews" / mask_name
        if not gt_path.is_file() or not pred_path.is_file():
            continue
        gt = np.asarray(Image.open(gt_path).convert("L")) == 255
        pr = np.asarray(Image.open(pred_path).convert("L")) == 255
        if gt.shape != pr.shape:
            continue
        tp = int((gt & pr).sum())
        fp = int((~gt & pr).sum())
        fn = int((gt & ~pr).sum())
        union = tp + fp + fn
        iou = tp / union if union else 0.0
        dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        rows.append({
            "image_id": iid,
            "iou": iou,
            "dice": dice,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "particle_pct": float(gt.mean() * 100.0),
        })
    rows.sort(key=lambda r: r["iou"])
    return rows


def _read_history_highlights(run_dir: Path) -> list[dict]:
    history_path = run_dir / "history.csv"
    if not history_path.is_file():
        return []
    with history_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_run_record(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "best_metrics.json").read_text(encoding="utf-8"))
    summary_path = run_dir / "training_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    model_key = summary.get("model") or config.get("model", "hrnet_w32")
    meta = _resolve_meta(model_key, summary)
    derived = _derived_from_confmat(metrics["confusion_matrix"])
    per_image = _per_image_native_stats(run_dir, config)
    img_ious = [r["iou"] for r in per_image]

    avg_infer_ms = metrics.get("avg_infer_ms")
    if avg_infer_ms is None:
        avg_infer_ms = summary.get("avg_infer_ms")
    fps = metrics.get("fps")
    if fps is None:
        fps = summary.get("fps")
    if fps is None and avg_infer_ms and avg_infer_ms > 0:
        fps = 1000.0 / avg_infer_ms

    return {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "model": meta["model"],
        "display_name": meta["display_name"],
        "family": meta["family"],
        "backbone": meta["backbone"],
        "size": config.get("size"),
        "batch_size": config.get("batch_size"),
        "lr": config.get("lr"),
        "seed": config.get("seed"),
        "val_percent": config.get("val_percent"),
        "total_params": summary.get("total_params"),
        "trainable_params": summary.get("trainable_params"),
        "gflops": summary.get("gflops"),
        "peak_vram_infer_mb": summary.get("peak_vram_infer_mb"),
        "peak_vram_train_mb": summary.get("peak_vram_train_mb"),
        "train_vram_note": summary.get("train_vram_note"),
        "epochs_completed": summary.get("epochs_completed"),
        "best_epoch": summary.get("best_epoch"),
        "stop_reason": summary.get("stop_reason"),
        "train_time_sec": summary.get("train_time_sec"),
        "avg_epoch_sec": summary.get("avg_epoch_sec"),
        "avg_infer_ms": avg_infer_ms,
        "fps": fps,
        "particle_iou": metrics.get("particle_iou"),
        "particle_pa": metrics.get("particle_pa"),
        "particle_precision": metrics.get("particle_precision", derived["precision"]),
        "particle_dice": metrics.get("particle_dice", derived["dice"]),
        "background_iou": metrics["iou"].get("Background"),
        "miou": metrics.get("miou"),
        "mpa": metrics.get("mpa"),
        "val_ce": metrics.get("val_ce"),
        "confusion_matrix": metrics["confusion_matrix"],
        "derived": derived,
        "per_image": per_image,
        "per_image_mean_iou": float(np.mean(img_ious)) if img_ious else None,
        "per_image_median_iou": float(np.median(img_ious)) if img_ious else None,
        "per_image_std_iou": float(np.std(img_ious)) if img_ious else None,
        "config": config,
        "summary": summary,
    }


def generate_run_report(run_dir: Path) -> Path:
    """Write a standalone Markdown report (`REPORT.md`) inside `run_dir`."""
    run_dir = Path(run_dir)
    rec = load_run_record(run_dir)
    d = rec["derived"]
    history = _read_history_highlights(run_dir)

    lines = [
        f"# Model Report — {rec['display_name']}",
        "",
        "## 1. Model & Run Configuration",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Model key | `{rec['model']}` |",
        f"| Architecture family | {rec['family']} |",
        f"| Backbone | `{rec['backbone']}` |",
        f"| Total / Trainable params | {_params_m(rec['total_params'])} / {_params_m(rec['trainable_params'])} |",
        f"| Compute (GFLOPs @ b=1) | {_gflops(rec['gflops'])} |",
        f"| Peak VRAM (Infer / Train) | {_vram_pair(rec['peak_vram_infer_mb'], rec['peak_vram_train_mb'], rec['train_vram_note'])} |",
        f"| Input size / Batch size / LR | `{rec['size']}` / `{rec['batch_size']}` / `{rec['lr']}` |",
        f"| Split (seed / val%) | `{rec['seed']}` / `{rec['val_percent']}%` |",
        f"| Best epoch / Completed | `{rec['best_epoch']}` / `{rec['epochs_completed']}` (`{rec['stop_reason']}`) |",
        f"| Training time (total / per epoch) | {_duration(rec['train_time_sec'])} / {_duration(rec['avg_epoch_sec'])} |",
        f"| Inference latency (per val image) | {_infer_speed(rec['avg_infer_ms'], rec['fps'])} |",
        "",
        "## 2. Overall Validation Metrics (Global Pixel-Level)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Particle IoU** | **{_pct(rec['particle_iou'])}** |",
        f"| **Particle Dice (F1)** | **{_pct(rec['particle_dice'])}** |",
        f"| Particle Precision | {_pct(rec['particle_precision'])} |",
        f"| Particle Recall (PA) | {_pct(rec['particle_pa'])} |",
        f"| Background IoU | {_pct(rec['background_iou'])} |",
        f"| **2-class mIoU** | **{_pct(rec['miou'])}** |",
        f"| 2-class mPA | {_pct(rec['mpa'])} |",
        f"| Validation CE Loss | {_num(rec['val_ce'], '.4f')} |",
        "",
        "## 3. Confusion Matrix (Rows = GT, Columns = Pred)",
        "",
        "| GT \\ Pred | Background (0) | Particle (255) |",
        "|---|---|---|",
        f"| **Background (0)** | {d['tn']:,} ({d['bg_row_pct'][0]:.2f}%) | {d['fp']:,} ({d['bg_row_pct'][1]:.2f}%) |",
        f"| **Particle (255)** | {d['fn']:,} ({d['fg_row_pct'][0]:.2f}%) | {d['tp']:,} ({d['fg_row_pct'][1]:.2f}%) |",
        "",
    ]

    if rec["per_image"]:
        rows = rec["per_image"]
        lines.extend([
            "## 4. Per-Image Validation Breakdown (Native Resolution)",
            "",
            f"- **Images evaluated**: {len(rows)}",
            f"- **Mean ± Std IoU**: {_pct(rec['per_image_mean_iou'])} ± {_pct(rec['per_image_std_iou'])}",
            f"- **Median IoU**: {_pct(rec['per_image_median_iou'])} "
            f"(Min: {_pct(rows[0]['iou'])}, Max: {_pct(rows[-1]['iou'])})",
            "",
            "### Lowest 5 Validation Images",
            "",
            "| Image ID | Particle IoU | Dice | FP (px) | FN (px) | GT Area (%) |",
            "|---|---|---|---|---|---|",
        ])
        for r in rows[:5]:
            lines.append(
                f"| `{r['image_id']}` | {_pct(r['iou'])} | {_pct(r['dice'])} | "
                f"{r['fp']:,} | {r['fn']:,} | {r['particle_pct']:.2f}% |"
            )
        lines.extend([
            "",
            "### Highest 5 Validation Images",
            "",
            "| Image ID | Particle IoU | Dice | FP (px) | FN (px) | GT Area (%) |",
            "|---|---|---|---|---|---|",
        ])
        for r in reversed(rows[-5:]):
            lines.append(
                f"| `{r['image_id']}` | {_pct(r['iou'])} | {_pct(r['dice'])} | "
                f"{r['fp']:,} | {r['fn']:,} | {r['particle_pct']:.2f}% |"
            )
        lines.append("")

    if history:
        first_row = history[0]
        last_row = history[-1]
        best_row = max(history, key=lambda r: float(r["particle_iou"]))
        lines.extend([
            "## 5. Training Progression Summary",
            "",
            "| Milestone | Epoch | Train CE | Val CE | Particle IoU | 2-class mIoU |",
            "|---|---|---|---|---|---|",
            f"| First epoch | {first_row['epoch']} | {float(first_row['train_ce']):.4f} | "
            f"{float(first_row['val_ce']):.4f} | {_pct(float(first_row['particle_iou']))} | {_pct(float(first_row['miou']))} |",
            f"| **Best epoch** | **{best_row['epoch']}** | {float(best_row['train_ce']):.4f} | "
            f"{float(best_row['val_ce']):.4f} | **{_pct(float(best_row['particle_iou']))}** | **{_pct(float(best_row['miou']))}** |",
            f"| Final epoch | {last_row['epoch']} | {float(last_row['train_ce']):.4f} | "
            f"{float(last_row['val_ce']):.4f} | {_pct(float(last_row['particle_iou']))} | {_pct(float(last_row['miou']))} |",
            "",
        ])

    if rec["model"] == "otsu_classical" and "best_otsu_params" in rec["config"]:
        lines.extend([
            "## 5. Selected Classical Hyperparameters (Tuned on Train Split Only)",
            "",
            f"- Params: `{json.dumps(rec['config']['best_otsu_params'])}`",
            f"- Train-set Particle IoU: {_pct(rec['config'].get('train_particle_iou'))}",
            "",
        ])

    report_path = run_dir / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def generate_benchmark_report(run_dirs: list[Path], output_dir: Path) -> Path:
    """Generate per-model REPORT.md files plus a combined Q1/Q2 comparison table."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for rd in run_dirs:
        rd = Path(rd)
        if not (rd / "best_metrics.json").is_file() or not (rd / "config.json").is_file():
            continue
        generate_run_report(rd)
        records.append(load_run_record(rd))

    if not records:
        raise ValueError(f"No completed model runs with best_metrics.json found in {run_dirs}")

    # Sort descending by Particle IoU (classical baseline still included in ranking).
    records.sort(key=lambda r: r["particle_iou"] if r["particle_iou"] is not None else -1.0, reverse=True)

    csv_fields = [
        "model",
        "display_name",
        "family",
        "backbone",
        "size",
        "total_params",
        "trainable_params",
        "gflops",
        "peak_vram_infer_mb",
        "peak_vram_train_mb",
        "best_epoch",
        "train_time_sec",
        "avg_epoch_sec",
        "avg_infer_ms",
        "fps",
        "particle_iou",
        "particle_dice",
        "particle_precision",
        "particle_pa",
        "miou",
        "mpa",
        "per_image_mean_iou",
        "per_image_std_iou",
        "val_ce",
        "run_dir",
    ]
    with (output_dir / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k) for k in csv_fields})

    compact_json = [{k: r.get(k) for k in csv_fields} for r in records]
    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(compact_json, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Multi-Backbone Segmentation Benchmark Report",
        "",
        "Comparison across all evaluated models on the identical train/validation split (`0=Background`, `255=Particle`).",
        "",
        "## Summary Table (Sorted by Particle IoU)",
        "",
        "| Model | Family | Params (Total / Train) | GFLOPs | Peak VRAM (Inf/Tr) | Particle IoU | Dice (F1) | Precision | Recall (PA) | 2-class mIoU | Per-Img IoU (Mean±Std) | Train Time | Infer (ms / FPS) | Report |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        rel_report = Path(r["run_dir"]).resolve()
        try:
            report_link = (rel_report / "REPORT.md").relative_to(output_dir.resolve()).as_posix()
        except ValueError:
            report_link = str(rel_report / "REPORT.md")
        per_img_str = (
            f"{_pct(r['per_image_mean_iou'])} ± {_pct(r['per_image_std_iou'])}"
            if r["per_image_mean_iou"] is not None
            else "n/a"
        )
        lines.append(
            f"| **{r['display_name']}** | {r['family']} | "
            f"{_params_m(r['total_params'])} / {_params_m(r['trainable_params'])} | "
            f"{_gflops(r['gflops'])} | {_vram_pair(r['peak_vram_infer_mb'], r['peak_vram_train_mb'], r['train_vram_note'])} | "
            f"**{_pct(r['particle_iou'])}** | {_pct(r['particle_dice'])} | "
            f"{_pct(r['particle_precision'])} | {_pct(r['particle_pa'])} | "
            f"{_pct(r['miou'])} | {per_img_str} | "
            f"{_duration(r['train_time_sec'])} | {_infer_speed(r['avg_infer_ms'], r['fps'])} | "
            f"[REPORT.md]({report_link}) |"
        )

    lines.extend([
        "",
        "## Artifacts",
        "",
        "- CSV table: `benchmark_summary.csv`",
        "- JSON summary: `benchmark_summary.json`",
        "- Each model folder contains its own `REPORT.md`, `best_metrics.json`, `history.csv` (for DL models), and `validation_previews/`.",
        "",
    ])

    report_path = output_dir / "BENCHMARK_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Generate REPORT.md for a single run directory")
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        help="Scan all child run folders inside this directory and write per-model + BENCHMARK_REPORT.md",
    )
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        help="Explicit list of run directories to compare",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output directory for BENCHMARK_REPORT.md (defaults to --benchmark-dir or runs/benchmark)",
    )
    args = parser.parse_args()

    if args.run:
        path = generate_run_report(args.run)
        print("Wrote run report:", path)
        return

    run_dirs = []
    if args.benchmark_dir:
        run_dirs = sorted(p for p in args.benchmark_dir.iterdir() if p.is_dir())
    elif args.runs:
        run_dirs = list(args.runs)
    else:
        parser.error("Provide --run, --benchmark-dir, or --runs")

    out_dir = args.out or args.benchmark_dir or Path("runs/benchmark")
    path = generate_benchmark_report(run_dirs, out_dir)
    print("Wrote benchmark report:", path)


if __name__ == "__main__":
    main()
