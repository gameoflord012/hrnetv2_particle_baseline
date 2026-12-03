"""Segmentation model registry and built-in architectures.

To add a new model:
1. Create a folder `models/<my_model>/` with a class inheriting `BaseSegModel`.
2. Decorate it with `@register_model("<my_model>", display_name=..., family=..., backbone=...)`.
3. Import `models.<my_model>` below so it auto-registers.
"""
from models.base import (
    BaseSegModel,
    MODEL_META,
    MODEL_REGISTRY,
    build_model,
    list_models,
    register_model,
)

# Import built-in model modules so their @register_model decorators execute.
import models.hrnet_w32  # noqa: F401
from models.hrnet_w32 import HRNetW32Seg

__all__ = [
    "BaseSegModel",
    "HRNetW32Seg",
    "MODEL_META",
    "MODEL_REGISTRY",
    "build_model",
    "list_models",
    "register_model",
]
