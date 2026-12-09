"""Profile GFLOPs, Peak VRAM (inference & training), and clean inference latency per model.

Uses PyTorch's built-in `torch.utils.flop_counter.FlopCounterMode` (zero extra dependencies).

Examples:
  # 1) Profile all active models at size=320, train batch=4 and write standalone table:
  python preview/profile_models.py --size 320 --train-batch-size 4 --out runs/profile_320

  # 2) Profile models inside an existing benchmark folder, save into training_summary.json,
  #    and regenerate REPORT.md + BENCHMARK_REPORT.md with GFLOPs & Peak VRAM columns:
  python preview/profile_models.py --benchmark-dir runs/benchmark_all5_320_b6
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import NUM_CLASSES
from models import MODEL_META, MODEL_REGISTRY, build_model, list_models
from preview.report import generate_benchmark_report


def _fmt_params_m(val: int | None) -> str:
    if val is None:
        return "n/a"
    return "0.00M" if val == 0 else f"{val / 1e6:.2f}M"


def _fmt_gflops(val: float | None) -> str:
    return f"{val:.2f}" if val is not None else "n/a"


def _fmt_mb(val: float | None, note: str | None = None) -> str:
    if note:
        return note
    return f"{val:.0f} MiB" if val is not None else "n/a"


def _fmt_ms_fps(ms: float | None, fps: float | None) -> str:
    if ms is None:
        return "n/a"
    return f"{ms:.1f} ms ({fps:.1f} FPS)" if fps is not None else f"{ms:.1f} ms"


def _clear_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)


def profile_single_model(
    model_key: str,
    *,
    size: int = 320,
    train_batch_size: int = 4,
    freeze_encoder: bool = False,
    device: torch.device,
    warmup: int = 3,
    repeats: int = 10,
) -> dict:
    """Measure params, forward GFLOPs (b=1), inference Peak VRAM/latency, and training Peak VRAM."""
    meta = MODEL_META.get(
        model_key,
        {"display_name": model_key, "family": "Segmentation Model", "backbone": model_key},
    )

    _clear_cuda(device)
    model = build_model(model_key, NUM_CLASSES, imagenet_pretrained=False)
    model.freeze_encoder(freeze_encoder)
    total_params, trainable_params = model.count_parameters()

    # Classical / zero-parameter models execute on CPU without PyTorch FLOPs or GPU VRAM.
    if total_params == 0:
        x_cpu = torch.zeros((1, 3, size, size), dtype=torch.float32)
        model.eval()
        with torch.no_grad():
            for _ in range(max(1, warmup)):
                _ = model.predict(model(x_cpu))
            t0 = time.perf_counter()
            for _ in range(max(1, repeats)):
                _ = model.predict(model(x_cpu))
            infer_ms = (time.perf_counter() - t0) * 1000.0 / max(1, repeats)
        fps = 1000.0 / infer_ms if infer_ms > 0 else None
        del model, x_cpu
        return {
            "model": model_key,
            "display_name": meta["display_name"],
            "family": meta["family"],
            "backbone": meta["backbone"],
            "size": size,
            "train_batch_size": train_batch_size,
            "freeze_encoder": freeze_encoder,
            "total_params": 0,
            "trainable_params": 0,
            "gflops": None,
            "peak_vram_infer_mb": 0.0,
            "peak_vram_train_mb": 0.0,
            "train_vram_note": None,
            "profile_infer_ms": round(infer_ms, 3),
            "profile_fps": round(fps, 2) if fps is not None else None,
        }

    # 1) Forward GFLOPs at batch=1, size x size (PyTorch built-in FlopCounterMode).
    gflops: float | None = None
    model.eval()
    try:
        x_flop = torch.zeros((1, 3, size, size), dtype=torch.float32)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = model(x_flop)
        gflops = float(fc.get_total_flops()) / 1e9
        del x_flop
    except Exception as exc:
        print(f"[Warn] Failed to count GFLOPs for {model_key}: {exc}")

    # 2) Inference Peak VRAM (batch=1) & clean latency.
    peak_vram_infer_mb: float | None = None
    infer_ms: float | None = None
    fps: float | None = None
    use_cuda = device.type == "cuda"

    del model
    _clear_cuda(device)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    model = build_model(model_key, NUM_CLASSES, imagenet_pretrained=False).to(device)
    model.eval()
    x_inf = torch.randn((1, 3, size, size), device=device)
    with torch.no_grad():
        for _ in range(max(1, warmup)):
            _ = model.predict(model(x_inf))
        if use_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(max(1, repeats)):
            _ = model.predict(model(x_inf))
        if use_cuda:
            torch.cuda.synchronize(device)
        infer_ms = (time.perf_counter() - t0) * 1000.0 / max(1, repeats)
        fps = 1000.0 / infer_ms if infer_ms > 0 else None
        if use_cuda:
            peak_vram_infer_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

    del model, x_inf
    _clear_cuda(device)

    # 3) Training Peak VRAM (1 full forward + loss + backward + Adam step).
    peak_vram_train_mb: float | None = None
    train_vram_note: str | None = None
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        try:
            model = build_model(model_key, NUM_CLASSES, imagenet_pretrained=False).to(device)
            model.freeze_encoder(freeze_encoder)
            model.train()
            if freeze_encoder:
                model.encoder.eval()
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.Adam(trainable, lr=5e-5) if trainable else None
            x_tr = torch.randn((train_batch_size, 3, size, size), device=device)
            y_tr = torch.randint(0, NUM_CLASSES, (train_batch_size, size, size), device=device)
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            outputs = model(x_tr)
            loss = model.compute_loss(outputs, y_tr, ignore_index=255)
            loss.backward()
            if opt is not None:
                opt.step()
            torch.cuda.synchronize(device)
            peak_vram_train_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            del model, opt, x_tr, y_tr, outputs, loss
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                train_vram_note = "OOM"
            else:
                train_vram_note = f"ERR: {str(exc).splitlines()[0][:40]}"
        finally:
            _clear_cuda(device)

    return {
        "model": model_key,
        "display_name": meta["display_name"],
        "family": meta["family"],
        "backbone": meta["backbone"],
        "size": size,
        "train_batch_size": train_batch_size,
        "freeze_encoder": freeze_encoder,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "gflops": round(gflops, 3) if gflops is not None else None,
        "peak_vram_infer_mb": round(peak_vram_infer_mb, 1) if peak_vram_infer_mb is not None else None,
        "peak_vram_train_mb": round(peak_vram_train_mb, 1) if peak_vram_train_mb is not None else None,
        "train_vram_note": train_vram_note,
        "profile_infer_ms": round(infer_ms, 3) if infer_ms is not None else None,
        "profile_fps": round(fps, 2) if fps is not None else None,
    }


def write_profile_report(records: list[dict], out_dir: Path, device_name: str) -> Path:
    """Write standalone MODEL_PROFILE.md, model_profile.csv, and model_profile.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "model",
        "display_name",
        "family",
        "backbone",
        "size",
        "train_batch_size",
        "freeze_encoder",
        "total_params",
        "trainable_params",
        "gflops",
        "peak_vram_infer_mb",
        "peak_vram_train_mb",
        "train_vram_note",
        "profile_infer_ms",
        "profile_fps",
    ]
    with (out_dir / "model_profile.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k) for k in fields})

    (out_dir / "model_profile.json").write_text(json.dumps(records, indent=2), encoding="utf-8")

    lines = [
        "# Model Compute & Memory Profile (GFLOPs & Peak VRAM)",
        "",
        f"- **Device**: `{device_name}`",
        "- **GFLOPs**: Forward pass FLOPs at `batch=1`, `size × size` via `torch.utils.flop_counter.FlopCounterMode`.",
        "- **Peak VRAM (Infer / Train)**: Peak CUDA allocated memory (`torch.cuda.max_memory_allocated`) during `batch=1` eval and 1 full train step (forward + backward + Adam).",
        "",
        "| Model | Family | Params (Total / Train) | Input | GFLOPs | Peak VRAM Infer (b=1) | Peak VRAM Train | Clean Infer (ms / FPS) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        tr_label = _fmt_mb(r["peak_vram_train_mb"], r["train_vram_note"])
        if r["peak_vram_train_mb"] is not None or r["train_vram_note"]:
            tr_label = f"{tr_label} (b={r['train_batch_size']})"
        lines.append(
            f"| **{r['display_name']}** | {r['family']} | "
            f"{_fmt_params_m(r['total_params'])} / {_fmt_params_m(r['trainable_params'])} | "
            f"`{r['size']}` | **{_fmt_gflops(r['gflops'])}** | "
            f"{_fmt_mb(r['peak_vram_infer_mb'])} | {tr_label} | "
            f"{_fmt_ms_fps(r['profile_infer_ms'], r['profile_fps'])} |"
        )
    lines.append("")

    md_path = out_dir / "MODEL_PROFILE.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def main():
    available = list_models()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=available,
        default=None,
        help=f"Models to profile (default: all registered {list(available)}, or all completed in --benchmark-dir)",
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=None,
        help="Optional completed benchmark folder: inject GFLOPs & Peak VRAM into each run's training_summary.json and regenerate BENCHMARK_REPORT.md",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output directory for MODEL_PROFILE.md (defaults to --benchmark-dir or runs/profile)")
    parser.add_argument("--size", type=int, default=320, help="Input resolution for standalone profiling")
    parser.add_argument("--train-batch-size", type=int, default=4, help="Batch size for training Peak VRAM profiling (overridden by run config.json when using --benchmark-dir unless --override-batch-size is set)")
    parser.add_argument("--override-batch-size", action="store_true", help="Force --train-batch-size even when reading runs from --benchmark-dir")
    parser.add_argument("--freeze-encoder", action="store_true", help="Profile training Peak VRAM with frozen encoder (standalone mode)")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations for inference latency")
    parser.add_argument("--repeats", type=int, default=10, help="Timed iterations for inference latency")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"[Profile] device={device_name}")

    records: list[dict] = []
    if args.benchmark_dir is not None:
        bench_dir = Path(args.benchmark_dir)
        out_dir = Path(args.out) if args.out is not None else bench_dir
        run_dirs: list[Path] = []
        target_keys = set(args.models) if args.models else None
        for child in sorted(p for p in bench_dir.iterdir() if p.is_dir()):
            cfg_path = child / "config.json"
            metrics_path = child / "best_metrics.json"
            if not cfg_path.is_file() or not metrics_path.is_file():
                continue
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            summary_path = child / "training_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
            model_key = summary.get("model") or cfg.get("model") or child.name
            if model_key not in MODEL_REGISTRY:
                print(f"[Skip] {child.name}: model `{model_key}` is not in MODEL_REGISTRY")
                continue
            if target_keys is not None and model_key not in target_keys:
                continue

            run_size = int(cfg.get("size", args.size))
            run_batch = args.train_batch_size if args.override_batch_size else int(cfg.get("batch_size", args.train_batch_size))
            run_freeze = bool(cfg.get("freeze_encoder", False))
            print(f"[Run] {model_key} (size={run_size}, train_batch={run_batch}, freeze={run_freeze}) ...", flush=True)
            rec = profile_single_model(
                model_key,
                size=run_size,
                train_batch_size=run_batch,
                freeze_encoder=run_freeze,
                device=device,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            records.append(rec)
            summary["gflops"] = rec["gflops"]
            summary["peak_vram_infer_mb"] = rec["peak_vram_infer_mb"]
            summary["peak_vram_train_mb"] = rec["peak_vram_train_mb"]
            summary["train_vram_batch_size"] = rec["train_batch_size"]
            summary["train_vram_note"] = rec["train_vram_note"]
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            run_dirs.append(child)
            print(
                f"      GFLOPs={_fmt_gflops(rec['gflops'])} | "
                f"VRAM infer={_fmt_mb(rec['peak_vram_infer_mb'])} | "
                f"VRAM train={_fmt_mb(rec['peak_vram_train_mb'], rec['train_vram_note'])} (b={run_batch}) | "
                f"infer={_fmt_ms_fps(rec['profile_infer_ms'], rec['profile_fps'])}",
                flush=True,
            )

        if not records:
            raise ValueError(f"No matching registered model runs found in {bench_dir}")
        profile_md = write_profile_report(records, out_dir, device_name)
        bench_md = generate_benchmark_report(run_dirs, bench_dir)
        print(f"[Done] Wrote {profile_md} and updated {bench_md}")
        return

    out_dir = Path(args.out) if args.out is not None else Path("runs/profile")
    model_keys = list(args.models) if args.models else list(available)
    for model_key in model_keys:
        print(f"[Run] {model_key} (size={args.size}, train_batch={args.train_batch_size}, freeze={args.freeze_encoder}) ...", flush=True)
        rec = profile_single_model(
            model_key,
            size=args.size,
            train_batch_size=args.train_batch_size,
            freeze_encoder=args.freeze_encoder,
            device=device,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        records.append(rec)
        print(
            f"      GFLOPs={_fmt_gflops(rec['gflops'])} | "
            f"VRAM infer={_fmt_mb(rec['peak_vram_infer_mb'])} | "
            f"VRAM train={_fmt_mb(rec['peak_vram_train_mb'], rec['train_vram_note'])} (b={args.train_batch_size}) | "
            f"infer={_fmt_ms_fps(rec['profile_infer_ms'], rec['profile_fps'])}",
            flush=True,
        )
    profile_md = write_profile_report(records, out_dir, device_name)
    print(f"[Done] Wrote {profile_md}")


if __name__ == "__main__":
    main()
