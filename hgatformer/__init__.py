"""HGAT-Former: hybrid CNN-Transformer nuclei segmentation for csPWS microscopy."""

__version__ = "1.0.0"

from .model import build_hgatformer, build_advanced_hybrid_unet, DEFAULT_CONFIG, MAIN_OUTPUT
from .inference import create_model_from_pretrained, predict_probability, segment_image
from .postprocessing import postprocess_prediction
from .metrics import calculate_pixel_metrics, calculate_hausdorff_distance

__all__ = [
    "build_hgatformer",
    "build_advanced_hybrid_unet",
    "DEFAULT_CONFIG",
    "MAIN_OUTPUT",
    "create_model_from_pretrained",
    "predict_probability",
    "segment_image",
    "postprocess_prediction",
    "calculate_pixel_metrics",
    "calculate_hausdorff_distance",
]
