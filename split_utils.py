"""Reusable, reproducible train/validation splitting for dataset IDs."""
import json
import math
from pathlib import Path

import numpy as np


def make_split(
    item_ids,
    output_dir,
    seed,
    val_percent=20.0,
    source_fingerprint=None,
    fingerprint_key="source_fingerprint",
):
    """Create or load a persisted split for arbitrary JSON-serializable IDs.

    Set ``val_percent=None`` to load an existing split without creating one or
    validating its historical percentage.
    """
    ids = list(item_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Dataset IDs must be nonempty and unique")
    if val_percent is not None and (
        not math.isfinite(val_percent) or not 0 < val_percent < 100
    ):
        raise ValueError("val_percent must be between 0 and 100")

    output_dir = Path(output_dir)
    split_path = output_dir / "split.json"
    val_n = (
        math.ceil(len(ids) * val_percent / 100)
        if val_percent is not None
        else None
    )

    if split_path.exists():
        result = json.loads(split_path.read_text())
        train, val = result["train"], result["val"]
        fingerprint_matches = (
            source_fingerprint is None
            or result.get(fingerprint_key) == source_fingerprint
        )
        if (
            not fingerprint_matches
            or not train
            or not val
            or set(train) & set(val)
            or len(set(train + val)) != len(train + val)
            or set(train + val) != set(ids)
        ):
            raise ValueError(
                "Split does not match this dataset; use a new output directory"
            )
        if val_percent is not None and (
            len(val) != val_n
            or (
                "val_percent" in result
                and result["val_percent"] != val_percent
            )
        ):
            raise ValueError(
                "Saved split uses a different validation percentage; "
                "use a new output directory"
            )
        return train, val

    if val_percent is None:
        raise FileNotFoundError("Saved validation split is required")
    if val_n < 1 or len(ids) < val_n + 2:
        raise ValueError(f"Not enough items for {val_n} validation items")

    shuffled_ids = ids.copy()
    np.random.default_rng(seed).shuffle(shuffled_ids)
    train, val = sorted(shuffled_ids[val_n:]), sorted(shuffled_ids[:val_n])
    result = {
        "train": train,
        "val": val,
        "seed": seed,
        "val_percent": val_percent,
    }
    if source_fingerprint is not None:
        result[fingerprint_key] = source_fingerprint
    split_path.write_text(json.dumps(result, indent=2))
    return train, val
