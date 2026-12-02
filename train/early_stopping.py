"""Track validation mIoU and stop after prolonged lack of improvement."""
import math


class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.reference = -math.inf
        self.bad_epochs = 0

    def update(self, score):
        if score is None or not math.isfinite(score):
            raise ValueError("Validation foreground mIoU must be finite")
        if score > self.reference + self.min_delta:
            self.reference = score
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.patience > 0 and self.bad_epochs >= self.patience
