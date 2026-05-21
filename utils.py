from pathlib import Path

import cv2
import numpy as np


IMG_SIZE = (224, 224)
MODEL_PATH = Path("model") / "model.h5"
CLASS_NAMES = {
    0: "DEFECT",
    1: "PASS",
}


def load_image_rgb(image_path):
    """Load an image from disk as RGB for consistency with Keras training."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preprocess_rgb(image_rgb):
    image = cv2.resize(image_rgb, IMG_SIZE)
    image = image.astype("float32") / 255.0
    return np.expand_dims(image, axis=0)


def preprocess_bgr(image_bgr):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return preprocess_rgb(image_rgb)


def label_from_score(score, threshold=0.5):
    label_index = int(score > threshold)
    return CLASS_NAMES[label_index]


def find_first_image(folder):
    folder = Path(folder)
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        match = next(folder.rglob(pattern), None)
        if match:
            return match
    raise FileNotFoundError(f"No image files found in {folder}")
