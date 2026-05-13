import os
import shutil
import random

SOURCE_PATH = r"C:\Zaalima Internship\Retail - Automated Visual Quality Control\pcb-defect-dataset"

BASE_PATH = r"C:\Zaalima Internship\Retail - Automated Visual Quality Control\data"

train_defect = os.path.join(BASE_PATH, "train", "defect")
train_normal = os.path.join(BASE_PATH, "train", "normal")
test_defect = os.path.join(BASE_PATH, "test", "defect")
test_normal = os.path.join(BASE_PATH, "test", "normal")

# Create folders
for path in [train_defect, train_normal, test_defect, test_normal]:
    os.makedirs(path, exist_ok=True)

def copy_images(src_folder, train_dest, test_dest):
    files = os.listdir(src_folder)

    files = [f for f in files if f.lower().endswith(('.jpg','.png','.jpeg'))]

    random.shuffle(files)

    split = int(0.8 * len(files))
    train_files = files[:split]
    test_files = files[split:]

    for f in train_files:
        shutil.copy(os.path.join(src_folder, f), os.path.join(train_dest, f))

    for f in test_files:
        shutil.copy(os.path.join(src_folder, f), os.path.join(test_dest, f))

for root, dirs, files in os.walk(SOURCE_PATH):
    
    if len(files) == 0:
        continue

    # keep only image files
    image_files = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    if len(image_files) == 0:
        continue

    folder_name = os.path.basename(root).lower()

    if "good" in folder_name or "normal" in folder_name:
        copy_images(root, train_normal, test_normal)
    else:
        copy_images(root, train_defect, test_defect)

print(" PCB dataset prepared")