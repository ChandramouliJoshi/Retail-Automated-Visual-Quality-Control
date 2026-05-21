import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from utils import IMG_SIZE, MODEL_PATH


BATCH_SIZE = 32


def build_model():
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )
    base_model.trainable = False

    model = models.Sequential(
        [
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def make_generators(data_dir, batch_size):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=0.2)

    train_data = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        classes=["defect", "normal"],
        class_mode="binary",
        subset="training",
        shuffle=True,
    )
    val_data = val_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        classes=["defect", "normal"],
        class_mode="binary",
        subset="validation",
        shuffle=False,
    )
    return train_data, val_data


def get_class_weights(classes):
    labels, counts = np.unique(classes, return_counts=True)
    total = counts.sum()
    return {
        int(label): float(total / (len(labels) * count))
        for label, count in zip(labels, counts)
    }


def save_learning_curves(history, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.history["accuracy"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["accuracy"], label="Training accuracy")
    plt.plot(epochs, history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["loss"], label="Training loss")
    plt.plot(epochs, history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss.png", dpi=150)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Train MobileNetV2 PCB classifier.")
    parser.add_argument("--data-dir", default="data/train")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--model-path", default=str(MODEL_PATH))
    parser.add_argument("--plots-dir", default="outputs/plots")
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Training folder not found: {data_dir}")

    train_data, val_data = make_generators(data_dir, args.batch_size)
    print("Class mapping:", train_data.class_indices)

    model = build_model()
    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(model_path, monitor="val_accuracy", save_best_only=True),
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ]

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=args.epochs,
        class_weight=get_class_weights(train_data.classes),
        callbacks=callbacks,
    )

    model.save(model_path)
    save_learning_curves(history, Path(args.plots_dir))
    print(f"Saved model to {model_path}")
    print(f"Saved learning curves to {args.plots_dir}")


if __name__ == "__main__":
    main()
