"""Classical Otsu + Morphology segmentation model package."""
from models.otsu_classical.model import OtsuClassicalSeg, predict_otsu

__all__ = ["OtsuClassicalSeg", "predict_otsu"]
