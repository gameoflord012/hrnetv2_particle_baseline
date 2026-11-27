import math


class IoUEarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_iou = -math.inf
        self.wait = 0
        self.last_iou = None

    def update(self, intersection, union):
        if union <= 0:
            raise ValueError("Cannot compute IoU: output union is zero")
        score = intersection / union
        if not math.isfinite(score):
            raise ValueError("IoU must be finite")
        self.last_iou = score

        if score > self.best_iou + self.min_delta:
            self.best_iou = score
            self.wait = 0
        else:
            self.wait += 1

        should_stop = self.patience > 0 and self.wait >= self.patience
        return should_stop

    def update_from_metrics(self, metrics, logger, iteration, metric_name="validation"):
        if self.patience == 0:
            return False

        should_stop = self.update(
            metrics["iou/new_i_224"],
            metrics["iou/new_u_224"],
        )
        logger.log_scalar(f"{metric_name}/early_stopping_wait", self.wait, iteration)
        if should_stop:
            print(
                f"Early stopping at iteration {iteration}: {metric_name} IoU "
                f"did not improve by more than {self.min_delta} for "
                f"{self.patience} report windows."
            )
        return should_stop


TrainingIoUEarlyStopping = IoUEarlyStopping
