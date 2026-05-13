import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model

model = load_model("model/model.h5")

def preprocess(frame):
    img = cv2.resize(frame, (224,224))
    img = img / 255.0
    return np.expand_dims(img, axis=0)

cap = cv2.VideoCapture(0)
prev = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    pred = model.predict(preprocess(frame))[0][0]

    label = "PASS" if pred > 0.5 else "DEFECT"
    color = (0,255,0) if label=="PASS" else (0,0,255)

    now = time.time()
    fps = 1/(now-prev)
    prev = now

    cv2.putText(frame, label, (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(frame, f"FPS:{int(fps)}", (20,90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    cv2.imshow("PCB QC", frame)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()