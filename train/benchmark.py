"""Run all registered models in `models/` on the identical split and generate per-model + combined reports."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import TRAIN as TRAIN_DEFAULTS
from models import list_models
from preview.report import generate_benchmark_report


DISABLED_MODELS = {"psp_resnet50_os8"}


def main():
    available = list_models()
    default_models = [m for m in available if m not in DISABLED_MODELS]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=available,
        default=default_models,
        help=f"Registered models to benchmark (default: {default_models})",
    )
    parser.add_argument("--images", type=Path, default=TRAIN_DEFAULTS["images"])
    parser.add_argument("--masks", type=Path, default=TRAIN_DEFAULTS["masks"])
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=TRAIN_DEFAULTS["grad_accum"])
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=TRAIN_DEFAULTS["amp"],
        help="Enable CUDA automatic mixed precision (fp16) during training",
    )
    parser.add_argument("--epochs", type=int, default=TRAIN_DEFAULTS["epochs"])
    parser.add_argument("--lr", type=float, default=TRAIN_DEFAULTS["lr"])
    parser.add_argument(
        "--freeze-encoder",
        action=argparse.BooleanOptionalAction,
        default=TRAIN_DEFAULTS["freeze_encoder"],
        help="Freeze backbone encoder weights and BatchNorm statistics",
    )
    parser.add_argument("--patience", type=int, default=TRAIN_DEFAULTS["patience"])
    parser.add_argument("--scheduler-factor", type=float, default=TRAIN_DEFAULTS["scheduler_factor"])
    parser.add_argument("--scheduler-patience", type=int, default=TRAIN_DEFAULTS["scheduler_patience"])
    parser.add_argument("--seed", type=int, default=TRAIN_DEFAULTS["seed"])
    parser.add_argument("--val-percent", type=float, default=TRAIN_DEFAULTS["val_percent"])
    parser.add_argument("--workers", type=int, default=TRAIN_DEFAULTS["workers"])
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip models that already have training_summary.json in their output folder",
    )
    args = parser.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    train_script = ROOT / "train" / "train.py"
    run_dirs: list[Path] = []
    bench_log_path = out_root / "benchmark.log"

    with bench_log_path.open("a", encoding="utf-8") as bench_log:
        def emit(text: str):
            print(text, end="", flush=True)
            bench_log.write(text)
            bench_log.flush()

        for idx, model_name in enumerate(args.models, start=1):
            model_dir = out_root / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            run_dirs.append(model_dir)
            if args.skip_existing and (model_dir / "training_summary.json").is_file():
                emit(f"[Skip] {model_name} already completed at {model_dir}\n")
                continue
            emit(f"\n=== [{idx}/{len(args.models)}] Running {model_name} -> {model_dir} ===\n")
            cmd = [
                sys.executable,
                "-u",
                str(train_script),
                "--model", model_name,
                "--images", str(args.images),
                "--masks", str(args.masks),
                "--out", str(model_dir),
                "--size", str(args.size),
                "--batch-size", str(args.batch_size),
                "--grad-accum", str(args.grad_accum),
                "--amp" if args.amp else "--no-amp",
                "--epochs", str(args.epochs),
                "--lr", str(args.lr),
                "--freeze-encoder" if args.freeze_encoder else "--no-freeze-encoder",
                "--patience", str(args.patience),
                "--scheduler-factor", str(args.scheduler_factor),
                "--scheduler-patience", str(args.scheduler_patience),
                "--seed", str(args.seed),
                "--val-percent", str(args.val_percent),
                "--workers", str(args.workers),
                "--max-train-batches", str(args.max_train_batches),
            ]
            model_log_path = model_dir / "train.log"
            with model_log_path.open("w", encoding="utf-8") as model_log:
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
                    model_log.write(line)
                    model_log.flush()
                if proc.wait() != 0:
                    raise subprocess.CalledProcessError(proc.returncode, cmd)

        report_path = generate_benchmark_report(run_dirs, out_root)
        emit(f"\n=== Benchmark complete! Combined report: {report_path} ===\n")


if __name__ == "__main__":
    main()
