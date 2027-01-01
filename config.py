"""Global run defaults. CLI flags override these values for an individual run."""
import argparse
import math
from pathlib import Path


# Edit these values, then run python train/train.py. Paths are relative to the cwd.
TRAIN = {
    "model": "hrnet_w32",
    "images": Path("images"),
    "masks": Path("images/binary_masks"),
    "out": None,  # Defaults to runs/<model> when not explicitly set.
    "size": 640,
    "seed": 42,
    "val_percent": 20.0,  # Validation percentage; train uses the remaining 80%.
    "epochs": 200,
    "batch_size": 4,
    "grad_accum": 1,
    "amp": False,
    "lr": 1e-4,
    "freeze_encoder": False,
    "aug_mode": "random",  # "random" (stochastic) or "fixed9" (9 deterministic independent ops).
    "eval_train_clean": False,  # Also evaluate model.eval() on unaugmented train images each epoch.
    "workers": 0,
    "max_train_batches": 0,  # 0 = all batches; positive values are for smoke tests.
    "patience": 10,  # Freeze epochs without a new best validation Particle IoU before stopping.
    "min_delta": 0.0,
    "scheduler_factor": 0.4,
    "scheduler_patience": 5,  # LR scheduler monitors validation CE, not mIoU.
}

# GPU smoke check shares data settings and LR with TRAIN.
GPU_CHECK = {"size": 320, "threads": 2}


def parse_args(argv=None, *, gpu_check=False):
    defaults = ({key: TRAIN[key] for key in
                 ("model", "images", "masks", "lr")}
                | GPU_CHECK) if gpu_check else TRAIN
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for name, default in defaults.items():
        options = {"default": default, "help": name.replace("_", " ")}
        if isinstance(default, bool):
            options["action"] = argparse.BooleanOptionalAction
        elif name == "out" or isinstance(default, Path):
            options["type"] = Path
        else:
            options["type"] = type(default)
        parser.add_argument("--" + name.replace("_", "-"), **options)
    args = parser.parse_args(argv)
    if not gpu_check and args.out is None:
        args.out = Path("runs") / args.model
    positive = ("size", "lr", "threads") if gpu_check else (
        "size", "lr", "batch_size", "grad_accum")
    for name in positive:
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} must be positive and finite")
    if not gpu_check:
        if not 0 < args.val_percent < 100:
            parser.error("val_percent must be between 0 and 100 (exclusive)")
        for name in ("workers", "epochs", "max_train_batches",
                     "patience", "min_delta", "scheduler_patience", "seed"):
            if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
                parser.error(f"{name} must be nonnegative and finite")
        if not 0 < args.scheduler_factor < 1:
            parser.error("scheduler_factor must be between 0 and 1")
        if args.epochs == 0:
            parser.error("epochs must be greater than zero")
        if args.aug_mode not in ("random", "fixed9"):
            parser.error("aug_mode must be 'random' or 'fixed9'")
    return args
