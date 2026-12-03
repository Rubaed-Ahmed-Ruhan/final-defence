"""Grad-CAM overlays for the binary and three-class guava classifiers."""

import numpy as np
from PIL import Image
import tensorflow as tf


def gradcam_heatmap(
    model: tf.keras.Model, batch: tf.Tensor, *, diseased: bool
) -> np.ndarray:
    """Return a normalized 2D activation map from the Conv_1 layer."""
    if any(layer.name == "mobilenetv2_1.00_224" for layer in model.layers):
        return _nested_heatmap(model, batch, class_index=0, complement=not diseased)
    feature_model = tf.keras.Model(
        inputs=model.inputs, outputs=[model.get_layer("Conv_1").output, model.outputs[0]]
    )
    with tf.GradientTape() as tape:
        tape.watch(batch)
        activations, outputs = feature_model([batch], training=False)
        probability = outputs[0, 0]
        score = probability if diseased else 1.0 - probability

    return _normalized_heatmap(activations, tape.gradient(score, activations))


def type_gradcam_heatmap(
    model: tf.keras.Model, batch: tf.Tensor, *, class_index: int
) -> np.ndarray:
    """Explain the selected softmax output through the grouped model's nested Conv_1."""
    if not 0 <= class_index < model.output_shape[-1]:
        raise ValueError("The requested class index is outside the model's output.")
    return _nested_heatmap(model, batch, class_index=class_index, complement=False)


def _nested_heatmap(model, batch, *, class_index: int, complement: bool) -> np.ndarray:
    backbone = model.get_layer("mobilenetv2_1.00_224")
    feature_model = tf.keras.Model(
        inputs=backbone.inputs,
        outputs=[backbone.get_layer("Conv_1").output, backbone.outputs[0]],
    )
    # Run both backbone outputs in one graph, then reuse the saved classification head.
    # This connects the selected class score to the very same Conv_1 activations.
    with tf.GradientTape() as tape:
        tape.watch(batch)
        activations, output = feature_model([batch], training=False)
        for layer in model.layers[model.layers.index(backbone) + 1:]:
            output = layer(output, training=False)
        score = output[0, class_index]
        if complement:
            score = 1.0 - score
    return _normalized_heatmap(activations, tape.gradient(score, activations))


def _normalized_heatmap(activations: tf.Tensor, gradients: tf.Tensor | None) -> np.ndarray:
    if gradients is None:
        raise ValueError("Conv_1 is disconnected from the prediction.")

    weights = tf.reduce_mean(gradients[0], axis=(0, 1))
    heatmap = tf.nn.relu(tf.reduce_sum(activations[0] * weights, axis=-1))
    tf.debugging.assert_all_finite(heatmap, "Grad-CAM produced non-finite values.")
    return tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap)).numpy()


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray) -> Image.Image:
    """Blend a warm highlight over the photo in proportion to activation."""
    photo = image.convert("RGB")
    photo.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    mask = Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 160)).resize(
        photo.size, Image.Resampling.BILINEAR
    )
    highlight = Image.new("RGB", photo.size, (255, 88, 35))
    return Image.composite(highlight, photo, mask)
