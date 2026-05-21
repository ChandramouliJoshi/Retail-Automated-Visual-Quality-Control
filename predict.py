import argparse
from pathlib import Path

import cv2
from tensorflow.keras.models import load_model

from utils import MODEL_PATH, find_first_image, label_from_score, load_image_rgb, preprocess_rgb


def parse_args():
    parser = argparse.ArgumentParser(description="Predict PASS/DEFECT for one PCB image.")
    parser.add_argument(
        "image",
        nargs="?",
        help="Path to an image. Defaults to the first image in data/test.",
    )
    parser.add_argument("--model-path", default=str(MODEL_PATH))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--show", action="store_true", help="Display the image window.")
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = Path(args.image) if args.image else find_first_image("data/test")

    model = load_model(args.model_path)
    image_rgb = load_image_rgb(image_path)
    score = float(model.predict(preprocess_rgb(image_rgb), verbose=0)[0][0])
    label = label_from_score(score, args.threshold)

    print(f"Image: {image_path}")
    print(f"Prediction: {label}")
    print(f"Normal/PASS probability: {score:.4f}")

    if args.show:
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(
            image_bgr,
            f"{label} ({score:.2f})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0) if label == "PASS" else (0, 0, 255),
            2,
        )
        cv2.imshow("PCB Prediction", image_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
