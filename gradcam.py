import argparse
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model

from utils import MODEL_PATH, find_first_image, load_image_rgb, preprocess_rgb


def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer
        if hasattr(layer, "layers"):
            nested = find_last_conv_layer(layer)
            if nested is not None:
                return nested
    return None


def make_gradcam_heatmap(model, image_array):
    base_model = model.layers[0]
    last_conv = find_last_conv_layer(base_model)
    if last_conv is None:
        raise RuntimeError("No convolutional layer found for Grad-CAM.")

    conv_model = Model(base_model.input, last_conv.output)
    classifier_input = tf.keras.Input(shape=last_conv.output.shape[1:])
    x = classifier_input
    for layer in model.layers[1:]:
        x = layer(x)
    classifier_model = Model(classifier_input, x)

    with tf.GradientTape() as tape:
        conv_outputs = conv_model(image_array)
        tape.watch(conv_outputs)
        predictions = classifier_model(conv_outputs)
        loss = predictions[:, 0]

    gradients = tape.gradient(loss, conv_outputs)
    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_gradients[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap).numpy()
    heatmap = np.maximum(heatmap, 0)
    max_value = np.max(heatmap)
    if max_value > 0:
        heatmap /= max_value
    return heatmap


def overlay_heatmap(image_rgb, heatmap, alpha=0.4):
    heatmap = cv2.resize(heatmap, (image_rgb.shape[1], image_rgb.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(heatmap, alpha, image_bgr, 1 - alpha, 0)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM overlay for a PCB image.")
    parser.add_argument(
        "image",
        nargs="?",
        help="Path to an image. Defaults to the first defect test image.",
    )
    parser.add_argument("--model-path", default=str(MODEL_PATH))
    parser.add_argument("--output", default="outputs/gradcam_overlay.jpg")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = Path(args.image) if args.image else find_first_image("data/test/defect")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = load_model(args.model_path)
    image_rgb = load_image_rgb(image_path)
    image_array = preprocess_rgb(image_rgb)
    heatmap = make_gradcam_heatmap(model, image_array)
    overlay = overlay_heatmap(image_rgb, heatmap)

    cv2.imwrite(str(output_path), overlay)
    print(f"Grad-CAM saved to {output_path}")

    if args.show:
        cv2.imshow("Grad-CAM", overlay)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
