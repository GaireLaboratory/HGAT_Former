"""Overlays and output images for qualitative inspection."""

import os

import cv2
import numpy as np


def color_overlay(image, ground_truth, prediction, alpha=0.15):
    """Red = false negative, green = false positive, yellow = true positive."""
    base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    colors = np.zeros_like(base)
    gt = ground_truth.astype(bool)
    pred = prediction.astype(bool)

    # OpenCV uses BGR order.
    colors[gt & ~pred] = (0, 0, 255)
    colors[~gt & pred] = (0, 255, 0)
    colors[gt & pred] = (0, 255, 255)

    active = gt | pred
    blended = cv2.addWeighted(base, 1.0 - alpha, colors, alpha, 0)
    output = base.copy()
    output[active] = blended[active]
    return output


def contour_overlay(image, ground_truth, prediction, thickness=2):
    """Ground-truth contours in red, predicted contours in green."""
    output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for mask, color in [(ground_truth, (0, 0, 255)), (prediction, (0, 255, 0))]:
        if mask is None:
            continue
        contours, _ = cv2.findContours(
            mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(output, contours, -1, color, thickness)
    return output


def _write(path, array, png_compression=1):
    if not cv2.imwrite(path, np.asarray(array, dtype=np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, png_compression]):
        raise IOError(f"Could not save image: {path}")


def save_outputs(output_dir, key, image, probability, prediction, ground_truth=None):
    """Save probability map, binary mask and overlays as lossless PNGs.

    Without a ground-truth mask, only prediction-based outputs are written.
    """
    os.makedirs(output_dir, exist_ok=True)
    probability_gray = np.rint(np.clip(probability, 0.0, 1.0) * 255.0).astype(np.uint8)

    outputs = {
        "probability_color": cv2.applyColorMap(probability_gray, cv2.COLORMAP_MAGMA),
        "binary_prediction": prediction * 255,
        "predicted_nucleus_only": np.where(prediction.astype(bool), image, 0).astype(np.uint8),
    }

    if ground_truth is not None:
        nucleus_region = ground_truth.astype(bool) | prediction.astype(bool)
        nucleus_region_input = np.where(nucleus_region, image, 0).astype(np.uint8)
        outputs.update({
            "nucleus_region_input": nucleus_region_input,
            "nucleus_region_overlay": color_overlay(nucleus_region_input, ground_truth, prediction),
            "full_contour_overlay": contour_overlay(image, ground_truth, prediction),
            "nucleus_contour_overlay": contour_overlay(nucleus_region_input, ground_truth, prediction),
        })
    else:
        outputs["full_contour_overlay"] = contour_overlay(image, None, prediction)

    for name, output in outputs.items():
        _write(os.path.join(output_dir, f"{key}__{name}.png"), output)
