import argparse
import time

import cv2
from tensorflow.keras.models import load_model

from utils import MODEL_PATH, label_from_score, preprocess_bgr


def parse_args():
    parser = argparse.ArgumentParser(description="Run live PCB PASS/DEFECT detection.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model-path", default=str(MODEL_PATH))
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    model = load_model(args.model_path)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    prev = time.time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Could not read frame from webcam.")
                break

            score = float(model.predict(preprocess_bgr(frame), verbose=0)[0][0])
            label = label_from_score(score, args.threshold)
            color = (0, 255, 0) if label == "PASS" else (0, 0, 255)

            now = time.time()
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now

            cv2.putText(frame, f"{label} {score:.2f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"FPS: {int(fps)}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("PCB QC", frame)

            if cv2.waitKey(1) == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
