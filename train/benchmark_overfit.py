"""Controlled overfitting ablation: `fixed9` (9 deterministic ops) vs `random` (stochastic).

Runs both augmentation modes with identical model, split, hyperparams, and per-epoch
Train Clean evaluation (`model.eval()` on unaugmented train split) and writes
`<out>/OVERFIT_REPORT.md` + `<out>/ablation.log`.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import TRAIN as TRAIN_DEFAULTS
from models import list_models


def _pct(val) -> str:
    return f"{float(val) * 100:.2f}%" if val not in (None, "") else "n/a"


def _signed_pct(val) -> str:
    return f"{float(val) * 100:+.2f}%" if val not in (None, "") else "n/a"


def _flt(val, fmt=".4f") -> str:
    return format(float(val), fmt) if val not in (None, "") else "n/a"


def _summarize_mode(mode_dir: Path, mode: str) -> dict:
    summary = json.loads((mode_dir / "training_summary.json").read_text(encoding="utf-8"))
    with (mode_dir / "history.csv").open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    min_val_row = min(rows, key=lambda r: float(r["val_ce"]))
    best_iou_row = max(rows, key=lambda r: float(r["particle_iou"]))
    last_row = rows[-1]
    min_val_ce = float(min_val_row["val_ce"])
    final_val_ce = float(last_row["val_ce"])
    return {
        "mode": mode,
        "summary": summary,
        "rows": rows,
        "best_epoch": int(best_iou_row["epoch"]),
        "best_val_iou": float(best_iou_row["particle_iou"]),
        "best_tc_iou": float(best_iou_row["train_clean_iou"]) if best_iou_row.get("train_clean_iou") else None,
        "best_gap": float(best_iou_row["overfit_gap"]) if best_iou_row.get("overfit_gap") else None,
        "final_epoch": int(last_row["epoch"]),
        "final_val_iou": float(last_row["particle_iou"]),
        "final_tc_iou": float(last_row["train_clean_iou"]) if last_row.get("train_clean_iou") else None,
        "final_gap": float(last_row["overfit_gap"]) if last_row.get("overfit_gap") else None,
        "val_drop": float(best_iou_row["particle_iou"]) - float(last_row["particle_iou"]),
        "min_val_ce": min_val_ce,
        "min_val_ce_epoch": int(min_val_row["epoch"]),
        "final_val_ce": final_val_ce,
        "val_ce_drift": final_val_ce - min_val_ce,
    }


def write_overfit_report(out_root: Path, modes: list[str], model_name: str) -> Path:
    recs = [_summarize_mode(out_root / m, m) for m in modes if (out_root / m / "training_summary.json").is_file()]
    lines = [
        f"# Overfitting Ablation Report — `{model_name}` (`fixed9` vs `random`)",
        "",
        "Identical model, split, batch size, LR, and 810 samples/epoch. "
        "`Train Clean IoU` is measured with `model.eval()` on the 90 unaugmented training images "
        "so `Overfit Gap = Train Clean IoU - Val IoU` is directly comparable across both setups.",
        "",
        "## 1. Summary Comparison",
        "",
        "| Aug Mode | Best Val IoU (ep) | Train Clean @ Best | Gap @ Best | Final Val IoU (ep) | Train Clean @ Final | Gap @ Final | Val Drop After Best | Min Val CE (ep) | Final Val CE (Drift) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in recs:
        lines.append(
            f"| **`{r['mode']}`** | **{_pct(r['best_val_iou'])}** (ep {r['best_epoch']}) | "
            f"{_pct(r['best_tc_iou'])} | {_signed_pct(r['best_gap'])} | "
            f"{_pct(r['final_val_iou'])} (ep {r['final_epoch']}) | "
            f"{_pct(r['final_tc_iou'])} | **{_signed_pct(r['final_gap'])}** | "
            f"{_signed_pct(-r['val_drop'])} | "
            f"{_flt(r['min_val_ce'])} (ep {r['min_val_ce_epoch']}) | "
            f"{_flt(r['final_val_ce'])} ({r['val_ce_drift']:+.4f}) |"
        )

    lines.extend(["", "## 2. Epoch Progression Milestones", ""])
    for r in recs:
        lines.append(f"### `{r['mode']}`")
        lines.append("")
        lines.append("| Epoch | Train Clean CE | Val CE | Train Clean IoU | Val IoU | Overfit Gap |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        total = len(r["rows"])
        picks = sorted({1, 5, 10, 15, 20, 30, 40, total, r["best_epoch"]} & set(range(1, total + 1)))
        for ep in picks:
            row = r["rows"][ep - 1]
            mark = " *" if ep == r["best_epoch"] else ""
            lines.append(
                f"| {ep}{mark} | {_flt(row.get('train_clean_ce'))} | {_flt(row['val_ce'])} | "
                f"{_pct(row.get('train_clean_iou'))} | {_pct(row['particle_iou'])} | "
                f"{_signed_pct(row.get('overfit_gap'))} |"
            )
        lines.append("")

    report_path = out_root / "OVERFIT_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list_models(), default="hrnet_w32_linear")
    parser.add_argument("--modes", nargs="+", choices=("fixed9", "random"), default=["fixed9", "random"])
    parser.add_argument("--images", type=Path, default=TRAIN_DEFAULTS["images"])
    parser.add_argument("--masks", type=Path, default=TRAIN_DEFAULTS["masks"])
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark_overfit"))
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--patience", type=int, default=0, help="0 = run full epochs to inspect late overfitting")
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--scheduler-patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=TRAIN_DEFAULTS["seed"])
    parser.add_argument("--val-percent", type=float, default=TRAIN_DEFAULTS["val_percent"])
    parser.add_argument("--workers", type=int, default=TRAIN_DEFAULTS["workers"])
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    train_script = ROOT / "train" / "train.py"
    log_path = out_root / "benchmark_overfit.log"

    with log_path.open("a", encoding="utf-8") as main_log:
        def emit(text: str):
            print(text, end="", flush=True)
            main_log.write(text)
            main_log.flush()

        for idx, mode in enumerate(args.modes, start=1):
            mode_dir = out_root / mode
            mode_dir.mkdir(parents=True, exist_ok=True)
            if args.skip_existing and (mode_dir / "training_summary.json").is_file():
                emit(f"[Skip] {mode} already completed at {mode_dir}\n")
                continue
            emit(f"\n=== [{idx}/{len(args.modes)}] Running {args.model} (aug_mode={mode}) -> {mode_dir} ===\n")
            cmd = [
                sys.executable,
                "-u",
                str(train_script),
                "--model", args.model,
                "--images", str(args.images),
                "--masks", str(args.masks),
                "--out", str(mode_dir),
                "--size", str(args.size),
                "--batch-size", str(args.batch_size),
                "--epochs", str(args.epochs),
                "--lr", str(args.lr),
                "--no-freeze-encoder",
                "--aug-mode", mode,
                "--eval-train-clean",
                "--patience", str(args.patience),
                "--scheduler-factor", str(args.scheduler_factor),
                "--scheduler-patience", str(args.scheduler_patience),
                "--seed", str(args.seed),
                "--val-percent", str(args.val_percent),
                "--workers", str(args.workers),
                "--max-train-batches", str(args.max_train_batches),
            ]
            with (mode_dir / "train.log").open("w", encoding="utf-8") as mlog:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    emit(line)
                    mlog.write(line)
                    mlog.flush()
                if proc.wait() != 0:
                    raise subprocess.CalledProcessError(proc.returncode, cmd)

        report_path = write_overfit_report(out_root, list(args.modes), args.model)
        emit(f"\n=== Overfitting ablation complete! Report: {report_path} ===\n")


if __name__ == "__main__":
    main()
