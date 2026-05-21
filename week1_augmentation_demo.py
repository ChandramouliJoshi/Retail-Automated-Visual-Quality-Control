import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img

from utils import IMG_SIZE, find_first_image


def parse_args():
    parser = argparse.ArgumentParser(description="Create a Week 1 data augmentation demo grid.")
    parser.add_argument(
        "image",
        nargs="?",
        help="Source image. Defaults to the first image found in data/train.",
    )
    parser.add_argument("--output", default="outputs/augmentation_demo.png")
    parser.add_argument("--samples", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = Path(args.image) if args.image else find_first_image("data/train")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    datagen = ImageDataGenerator(
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
    )

    image = load_img(image_path, target_size=IMG_SIZE)
    image_array = img_to_array(image)
    batch = np.expand_dims(image_array, axis=0)

    cols = min(args.samples + 1, 3)
    rows = int(np.ceil((args.samples + 1) / cols))
    plt.figure(figsize=(cols * 3, rows * 3))

    plt.subplot(rows, cols, 1)
    plt.imshow(image_array.astype("uint8"))
    plt.title("Original")
    plt.axis("off")

    generator = datagen.flow(batch, batch_size=1)
    for index in range(args.samples):
        augmented = next(generator)[0].astype("uint8")
        plt.subplot(rows, cols, index + 2)
        plt.imshow(augmented)
        plt.title(f"Aug {index + 1}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Augmentation demo saved to {output_path}")


if __name__ == "__main__":
    main()
