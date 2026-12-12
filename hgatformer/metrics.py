"""
Evaluation metrics: IoU, Dice, sensitivity, specificity, pixel accuracy,
balanced pixel accuracy and Hausdorff distance in micrometers.

Conventions:
    - Empty ground truth and empty prediction give IoU = Dice = 1.
    - Hausdorff distance: two empty masks -> 0; exactly one empty mask -> inf.
"""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

# csPWS calibration: 120 nm per pixel in both directions.
PIXEL_SPACING_UM = (0.12, 0.12)


def calculate_pixel_metrics(ground_truth, prediction):
    gt = np.asarray(ground_truth).astype(bool)
    pred = np.asarray(prediction).astype(bool)

    tp = int(np.count_nonzero(gt & pred))
    tn = int(np.count_nonzero(~gt & ~pred))
    fp = int(np.count_nonzero(~gt & pred))
    fn = int(np.count_nonzero(gt & ~pred))

    actual_positive = tp + fn
    actual_negative = tn + fp
    union = tp + fp + fn
    dice_denominator = 2 * tp + fp + fn

    sensitivity = tp / actual_positive if actual_positive else 1.0
    specificity = tn / actual_negative if actual_negative else 1.0

    return {
        "IoU": tp / union if union else 1.0,
        "Dice": 2.0 * tp / dice_denominator if dice_denominator else 1.0,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Pixel Accuracy": (tp + tn) / (tp + tn + fp + fn),
        "Balanced Pixel Accuracy": 0.5 * (sensitivity + specificity),
    }


def calculate_hausdorff_distance(ground_truth, prediction, pixel_spacing_um=PIXEL_SPACING_UM, connectivity=1):
    """Largest nearest-surface distance between the two masks, in micrometers."""
    gt = np.asarray(ground_truth).astype(bool)
    pred = np.asarray(prediction).astype(bool)

    if not gt.any() and not pred.any():
        return 0.0
    if not gt.any() or not pred.any():
        return float("inf")

    structure = generate_binary_structure(2, connectivity)
    gt_surface = gt & ~binary_erosion(gt, structure=structure, border_value=0)
    pred_surface = pred & ~binary_erosion(pred, structure=structure, border_value=0)

    distance_to_gt = distance_transform_edt(~gt_surface, sampling=pixel_spacing_um)
    distance_to_pred = distance_transform_edt(~pred_surface, sampling=pixel_spacing_um)

    return float(max(distance_to_pred[gt_surface].max(), distance_to_gt[pred_surface].max()))
