"""
Inference utilities for HGAT-Former.

    model = create_model_from_pretrained("path/to/weights.hdf5")
    probability = predict_probability(model, image)        # float32, [0, 1]
    mask = segment_image(model, image, threshold=0.5)      # uint8, {0, 1}

Full images of any size are predicted with overlapping 512 x 512 patches
(stride 256 by default); overlapping probabilities are averaged. Optional
test-time augmentation averages four flips (none, horizontal, vertical, both).
Each patch is L2-normalized along image rows with
`tf.keras.utils.normalize(axis=1)`, exactly as during training.
"""

import os

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import normalize

from .model import build_hgatformer, DEFAULT_CONFIG, MAIN_OUTPUT
from .postprocessing import postprocess_prediction

HF_PREFIX = "hf_hub:"
DEFAULT_HF_FILENAME = "weight_focal_dice_nc3_hyformer.hdf5"


# =============================================================================
# Model loading
# =============================================================================
def _resolve_checkpoint(checkpoint_path, hf_filename=DEFAULT_HF_FILENAME, cache_dir=None):
    """Return a local file path for a local checkpoint or 'hf_hub:<user>/<repo>'."""
    if checkpoint_path.startswith(HF_PREFIX):
        from huggingface_hub import hf_hub_download

        repo_id = checkpoint_path[len(HF_PREFIX):]
        return hf_hub_download(repo_id=repo_id, filename=hf_filename, cache_dir=cache_dir)

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    return checkpoint_path


def create_model_from_pretrained(
    checkpoint_path,
    patch_size=512,
    hf_filename=DEFAULT_HF_FILENAME,
    cache_dir=None,
    **config_overrides,
):
    """Rebuild HGAT-Former and restore HDF5 weights.

    Args:
        checkpoint_path: local .hdf5 path or 'hf_hub:<user>/<repo>'.
        patch_size: spatial size the network is built for (512 for the
            released checkpoints; the Transformer bottleneck needs a fixed size).
        hf_filename: weight filename inside the Hugging Face repository.
        cache_dir: optional Hugging Face cache directory.
        **config_overrides: architecture settings; must match training.

    Returns:
        A tf.keras.Model whose outputs include 'nuclei_mask'.
    """
    config = {**DEFAULT_CONFIG, **config_overrides}
    config["input_shape"] = (patch_size, patch_size, config["input_shape"][-1])

    model = build_hgatformer(**config)
    if MAIN_OUTPUT not in model.output_names:
        raise ValueError(f"Expected an output named '{MAIN_OUTPUT}'; got {model.output_names}.")

    weights_path = _resolve_checkpoint(checkpoint_path, hf_filename, cache_dir)
    try:
        model.load_weights(weights_path)
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise RuntimeError(
            f"Could not load weights from {weights_path}. Confirm that the "
            "architecture settings match the training model and that "
            "TensorFlow < 2.16 (Keras 2) is installed."
        ) from error
    return model


# =============================================================================
# Patch placement: make sure image borders are covered
# =============================================================================
def get_start_positions(length, patch_size=512, stride=256):
    if length <= patch_size:
        return [0]

    positions = list(range(0, length - patch_size + 1, stride))
    if positions[-1] != length - patch_size:
        positions.append(length - patch_size)
    return positions


# =============================================================================
# Prediction of one patch batch: training normalization + optional flip TTA
# =============================================================================
def predict_patch_batch(model, patches, use_tta=True):
    batch = np.asarray(patches, dtype=np.float32)
    batch = normalize(batch, axis=1)
    inputs = batch[..., None].astype(np.float32)

    flips = [(), (2,), (1,), (1, 2)] if use_tta else [()]
    accumulated = np.zeros_like(inputs, dtype=np.float32)

    for axes in flips:
        transformed = np.flip(inputs, axis=axes).copy() if axes else inputs
        outputs = model(tf.convert_to_tensor(transformed), training=False)

        # Deep-supervision model: keep only the main 'nuclei_mask' head.
        if isinstance(outputs, dict):
            outputs = outputs[MAIN_OUTPUT]
        elif isinstance(outputs, (list, tuple)):
            outputs = outputs[model.output_names.index(MAIN_OUTPUT)]

        probability = np.clip(np.asarray(outputs, dtype=np.float32), 0.0, 1.0)
        if probability.shape != inputs.shape:
            raise ValueError(
                f"Prediction shape {probability.shape} does not match input shape {inputs.shape}."
            )

        if axes:
            probability = np.flip(probability, axis=axes)
        accumulated += probability

    return (accumulated / len(flips))[..., 0]


# =============================================================================
# Full-image inference: average probabilities over overlapping patches
# =============================================================================
def predict_probability(model, image, patch_size=512, stride=256, batch_size=4, use_tta=True):
    """Return the nuclear probability map (H x W, float32) of a grayscale image."""
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {image.shape}.")

    height, width = image.shape
    padded = cv2.copyMakeBorder(
        image,
        0, max(0, patch_size - height),
        0, max(0, patch_size - width),
        cv2.BORDER_CONSTANT,
        value=0,
    )
    padded_height, padded_width = padded.shape

    positions = [
        (y, x)
        for y in get_start_positions(padded_height, patch_size, stride)
        for x in get_start_positions(padded_width, patch_size, stride)
    ]

    probability_sum = np.zeros((padded_height, padded_width), np.float32)
    count_map = np.zeros_like(probability_sum)

    for start in range(0, len(positions), batch_size):
        selected = positions[start:start + batch_size]
        patches = [padded[y:y + patch_size, x:x + patch_size] for y, x in selected]
        predictions = predict_patch_batch(model, patches, use_tta=use_tta)

        for (y, x), patch_prediction in zip(selected, predictions):
            probability_sum[y:y + patch_size, x:x + patch_size] += patch_prediction
            count_map[y:y + patch_size, x:x + patch_size] += 1.0

    return (probability_sum / count_map)[:height, :width]


def segment_image(model, image, threshold=0.5, postprocess=True, **inference_kwargs):
    """Predict, threshold and (optionally) postprocess one grayscale image.

    Returns:
        (binary mask as uint8 {0, 1}, probability map as float32)
    """
    probability = predict_probability(model, image, **inference_kwargs)
    prediction = (probability >= threshold).astype(np.uint8)
    if postprocess:
        prediction = postprocess_prediction(prediction)
    return prediction, probability
