"""Postprocessing of binary predictions: closing, hole filling and removal of
small connected components."""

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

# 20 pixels = 20 x 0.0144 um^2 = 0.288 um^2 at 120 nm/pixel.
MIN_COMPONENT_AREA = 20


def postprocess_prediction(
    binary_prediction,
    closing_kernel_size=3,
    closing_iterations=1,
    min_component_area=MIN_COMPONENT_AREA,
    component_connectivity=8,
):
    prediction = (np.asarray(binary_prediction) > 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (closing_kernel_size, closing_kernel_size)
    )
    prediction = cv2.morphologyEx(
        prediction, cv2.MORPH_CLOSE, kernel, iterations=closing_iterations
    )
    prediction = binary_fill_holes(prediction.astype(bool)).astype(np.uint8)

    number_of_labels, labels, statistics, _ = cv2.connectedComponentsWithStats(
        prediction, connectivity=component_connectivity
    )
    keep = np.zeros(number_of_labels, dtype=np.uint8)
    if number_of_labels > 1:
        keep[1:] = (statistics[1:, cv2.CC_STAT_AREA] >= min_component_area).astype(np.uint8)
    return keep[labels]
