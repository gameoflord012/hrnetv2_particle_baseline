"""Track validation mIoU separately from the best-checkpoint selection."""
import math


class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.reference = -math.inf
        self.bad_epochs = 0

    def update(self, score, stage):
        if score is None or not math.isfinite(score):
            raise ValueError("Validation foreground mIoU must be finite")
        if stage == "freeze":
            # Freeze never stops early; carry its best score into unfreeze.
            self.reference = max(self.reference, score)
            self.bad_epochs = 0
        elif score > self.reference + self.min_delta:
            self.reference = score
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.patience > 0 and stage == "unfreeze" and self.bad_epochs >= self.patience
