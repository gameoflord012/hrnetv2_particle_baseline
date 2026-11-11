"""Global run defaults. CLI flags override these values for an individual run."""
import argparse
import math
from pathlib import Path


# Edit these values, then run python train.py. Paths are relative to the cwd.
TRAIN = {
    "annotations": Path("images/instances_default.json"),
    "images": Path("images"),
    "verified_background": False,  # True only when unlabeled pixels are verified background.
    "out": Path("runs/hrnetw32_baseline"),
    "size": 640,
    "seed": 42,
    "val_percent": 20.0,  # Validation percentage; train uses the remaining 80%.
    "init": "imagenet",  # imagenet or random; random requires freeze_epochs=0.
    "freeze_epochs": 50,
    "unfreeze_epochs": 100,
    "freeze_batch_size": 4,
    "unfreeze_batch_size": 2,
    "lr": 1e-4,
    "workers": 0,
    "max_train_batches": 0,  # 0 = all batches; positive values are for smoke tests.
    "patience": 5,  # Consecutive unfreeze epochs without improvement; 0 disables stopping.
    "min_delta": 0.0,  # Absolute mIoU gain required to reset patience; 0.001 = 0.1 percentage point.
    "scheduler_factor": 0.5,
    "scheduler_patience": 10,  # LR scheduler monitors validation CE, not mIoU.
}

# GPU smoke check shares data settings and LR with TRAIN.
GPU_CHECK = {"size": 320, "threads": 2}


def parse_args(argv=None, *, gpu_check=False):
    defaults = ({key: TRAIN[key] for key in
                 ("annotations", "images", "verified_background", "lr")}
                | GPU_CHECK) if gpu_check else TRAIN
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for name, default in defaults.items():
        options = {"default": default, "help": name.replace("_", " ")}
        if isinstance(default, bool):
            options["action"] = argparse.BooleanOptionalAction
        else:
            options["type"] = Path if isinstance(default, Path) else type(default)
        if name == "init":
            options["choices"] = ("imagenet", "random")
        parser.add_argument("--" + name.replace("_", "-"), **options)
    args = parser.parse_args(argv)
    positive = ("size", "lr", "threads") if gpu_check else (
        "size", "lr", "freeze_batch_size", "unfreeze_batch_size")
    for name in positive:
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} must be positive and finite")
    if not gpu_check:
        if not 0 < args.val_percent < 100:
            parser.error("val_percent must be between 0 and 100 (exclusive)")
        for name in ("workers", "freeze_epochs", "unfreeze_epochs", "max_train_batches",
                     "patience", "min_delta", "scheduler_patience", "seed"):
            if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
                parser.error(f"{name} must be nonnegative and finite")
        if not 0 < args.scheduler_factor < 1:
            parser.error("scheduler_factor must be between 0 and 1")
        if args.freeze_epochs + args.unfreeze_epochs == 0:
            parser.error("At least one training epoch is required")
        if args.init == "random" and args.freeze_epochs:
            parser.error("Random initialization requires --freeze-epochs 0")
    return args
