import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("model/model.h5")

def preprocess(img):
    img = cv2.resize(img, (224,224))
    img = img / 255.0
    return np.expand_dims(img, axis=0)

img = cv2.imread(r"C:\Zaalima Internship\Retail - Automated Visual Quality Control\data\test\defect\l_light_01_open_circuit_09_1_600.jpg")

pred = model.predict(preprocess(img))[0][0]

label = "PASS" if pred > 0.5 else "DEFECT"

print(label, pred)
cv2.imshow("Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()