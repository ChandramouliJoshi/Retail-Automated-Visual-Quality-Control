import os
import cv2
import numpy as np
import random

# INPUT FOLDER (your 10 images)
INPUT_FOLDER = r"C:\Zaalima Internship\Retail - Automated Visual Quality Control\data\train\normal_original"

# OUTPUT FOLDER (generated images)
OUTPUT_FOLDER = r"C:\Zaalima Internship\Retail - Automated Visual Quality Control\data\train\normal"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def augment_image(img):
    h, w = img.shape[:2]

    # random rotation
    angle = random.randint(-25, 25)
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
    img = cv2.warpAffine(img, M, (w, h))

    # random flip
    if random.random() > 0.5:
        img = cv2.flip(img, 1)

    # brightness change
    factor = random.uniform(0.7, 1.3)
    img = np.clip(img * factor, 0, 255).astype(np.uint8)

    # zoom (crop + resize)
    zoom = random.uniform(0.8, 1.0)
    new_h, new_w = int(h * zoom), int(w * zoom)
    y = random.randint(0, h - new_h)
    x = random.randint(0, w - new_w)
    img = img[y:y+new_h, x:x+new_w]
    img = cv2.resize(img, (w, h))

    return img

# load original images
images = [f for f in os.listdir(INPUT_FOLDER) if f.endswith(('.jpg','.png','.jpeg'))]

count = 0

for i in range(50):  # 50 loops × 10 images = 500 images
    for img_name in images:
        path = os.path.join(INPUT_FOLDER, img_name)
        img = cv2.imread(path)

        aug = augment_image(img)

        save_path = os.path.join(OUTPUT_FOLDER, f"aug_{count}.jpg")
        cv2.imwrite(save_path, aug)

        count += 1

print(f"Generated {count} images")