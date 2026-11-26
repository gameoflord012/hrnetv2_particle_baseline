__all__ = ["OnlineTransformDataset", "OfflineDataset", "SplitTransformDataset"]


def __getattr__(name):
    if name == "OnlineTransformDataset":
        from .online_dataset import OnlineTransformDataset
        return OnlineTransformDataset
    if name == "OfflineDataset":
        from .offline_dataset import OfflineDataset
        return OfflineDataset
    if name == "SplitTransformDataset":
        from .split_dataset import SplitTransformDataset
        return SplitTransformDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
