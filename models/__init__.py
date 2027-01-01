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
import models.hrnet_w32_ocr  # noqa: F401
import models.unet_resnet50  # noqa: F401
import models.deeplabv3plus_resnet50  # noqa: F401
import models.pspnet  # noqa: F401
import models.segformer_b4  # noqa: F401
import models.upernet_swin_base  # noqa: F401
import models.upernet_convnext_base  # noqa: F401
import models.psp_resnet50_os8  # noqa: F401
import models.otsu_classical  # noqa: F401
import models.kmeans_classical  # noqa: F401
from models.deeplabv3plus_resnet50 import DeepLabV3PlusResNet50Seg
from models.hrnet_w32 import HRNetW32Seg
from models.hrnet_w32_linear import HRNetW32LinearSeg
from models.hrnet_w32_ocr import HRNetW32OCRSeg
from models.kmeans_classical import KMeansClassicalSeg
from models.otsu_classical import OtsuClassicalSeg
from models.psp_resnet50_os8 import PSPResNet50OS8Seg
from models.pspnet import PSPNetSeg
from models.segformer_b4 import SegFormerB4Seg
from models.unet_resnet50 import UNetResNet50Seg
from models.upernet_convnext_base import UPerNetConvNeXtBaseSeg
from models.upernet_swin_base import UPerNetSwinBaseSeg

__all__ = [
    "BaseSegModel",
    "DeepLabV3PlusResNet50Seg",
    "HRNetW32LinearSeg",
    "HRNetW32OCRSeg",
    "HRNetW32Seg",
    "KMeansClassicalSeg",
    "MODEL_META",
    "MODEL_REGISTRY",
    "OtsuClassicalSeg",
    "PSPNetSeg",
    "PSPResNet50OS8Seg",
    "SegFormerB4Seg",
    "UNetResNet50Seg",
    "UPerNetConvNeXtBaseSeg",
    "UPerNetSwinBaseSeg",
    "build_model",
    "list_models",
    "register_model",
]
