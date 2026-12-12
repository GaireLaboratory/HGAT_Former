"""
Unit tests for HGAT-Former.

    pytest tests/

Set HGATFORMER_WEIGHTS=/path/to/weights.hdf5 to also test checkpoint loading.
"""

import os

import numpy as np
import pytest
import tensorflow as tf

from hgatformer import (
    build_hgatformer,
    create_model_from_pretrained,
    predict_probability,
    segment_image,
    postprocess_prediction,
    calculate_pixel_metrics,
    calculate_hausdorff_distance,
    MAIN_OUTPUT,
)
from hgatformer.inference import get_start_positions


@pytest.fixture(scope="module")
def model():
    tf.keras.backend.clear_session()
    return build_hgatformer()


def test_model_outputs(model):
    assert model.output_names == [MAIN_OUTPUT, "aux2_out", "aux1_out"]
    outputs = model(tf.zeros((1, 512, 512, 1)), training=False)
    for output in outputs:
        assert tuple(output.shape) == (1, 512, 512, 1)
        assert float(tf.reduce_min(output)) >= 0.0 and float(tf.reduce_max(output)) <= 1.0


def test_model_without_deep_supervision():
    model = build_hgatformer(deep_supervision=False)
    assert model.output_names == [MAIN_OUTPUT]


def test_sliding_window_positions_cover_image():
    assert get_start_positions(512) == [0]
    assert get_start_positions(1024) == [0, 256, 512]
    assert get_start_positions(1100)[-1] == 1100 - 512


def test_full_image_prediction_shape(model):
    image = (np.random.default_rng(0).random((600, 700)) * 255).astype(np.uint8)
    probability = predict_probability(model, image, use_tta=False)
    assert probability.shape == image.shape
    assert probability.min() >= 0.0 and probability.max() <= 1.0

    mask, _ = segment_image(model, image, threshold=0.5, use_tta=False)
    assert mask.shape == image.shape and set(np.unique(mask)) <= {0, 1}


def test_postprocessing_removes_small_objects_and_fills_holes():
    mask = np.zeros((100, 100), np.uint8)
    mask[10:40, 10:40] = 1
    mask[20:25, 20:25] = 0        # hole
    mask[80:83, 80:83] = 1        # 9-pixel speck
    out = postprocess_prediction(mask)
    assert out[22, 22] == 1
    assert out[81, 81] == 0


def test_metrics():
    gt = np.zeros((50, 50), np.uint8)
    gt[10:30, 10:30] = 1
    perfect = calculate_pixel_metrics(gt, gt)
    assert perfect["IoU"] == perfect["Dice"] == 1.0
    assert calculate_hausdorff_distance(gt, gt) == 0.0

    shifted = np.roll(gt, 5, axis=1)
    assert calculate_pixel_metrics(gt, shifted)["IoU"] == pytest.approx(300 / 500)
    assert calculate_hausdorff_distance(gt, shifted) == pytest.approx(5 * 0.12)

    empty = np.zeros_like(gt)
    assert calculate_hausdorff_distance(empty, empty) == 0.0
    assert calculate_hausdorff_distance(gt, empty) == float("inf")


@pytest.mark.skipif(not os.environ.get("HGATFORMER_WEIGHTS"), reason="HGATFORMER_WEIGHTS not set")
def test_pretrained_weights_load():
    tf.keras.backend.clear_session()
    model = create_model_from_pretrained(os.environ["HGATFORMER_WEIGHTS"])
    assert MAIN_OUTPUT in model.output_names
