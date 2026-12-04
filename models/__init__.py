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
import models.hrnet_w32_linear  # noqa: F401
import models.hrnet_w32  # noqa: F401
import models.hrnet_w32_gn  # noqa: F401
import models.psp_resnet50_os8  # noqa: F401
import models.otsu_classical  # noqa: F401
import models.kmeans_classical  # noqa: F401
from models.hrnet_w32 import HRNetW32Seg
from models.hrnet_w32_gn import HRNetW32GNSeg
from models.hrnet_w32_linear import HRNetW32LinearSeg
from models.kmeans_classical import KMeansClassicalSeg
from models.otsu_classical import OtsuClassicalSeg
from models.psp_resnet50_os8 import PSPResNet50OS8Seg

__all__ = [
    "BaseSegModel",
    "HRNetW32GNSeg",
    "HRNetW32LinearSeg",
    "HRNetW32Seg",
    "KMeansClassicalSeg",
    "MODEL_META",
    "MODEL_REGISTRY",
    "OtsuClassicalSeg",
    "PSPResNet50OS8Seg",
    "build_model",
    "list_models",
    "register_model",
]
