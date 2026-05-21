import argparse
import os
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def image_files(folder):
    return [path for path in Path(folder).iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS]


def copy_images(src_folder, train_dest, test_dest, test_size):
    files = image_files(src_folder)
    random.shuffle(files)

    split = int((1 - test_size) * len(files))
    groups = ((files[:split], train_dest), (files[split:], test_dest))

    for group, dest in groups:
        dest.mkdir(parents=True, exist_ok=True)
        for src in group:
            unique_name = f"{src.parent.name}_{src.name}"
            shutil.copy2(src, dest / unique_name)


def prepare_dataset(source_path, base_path, test_size, clean):
    base_path = Path(base_path)
    train_defect = base_path / "train" / "defect"
    train_normal = base_path / "train" / "normal"
    test_defect = base_path / "test" / "defect"
    test_normal = base_path / "test" / "normal"

    if clean and base_path.exists():
        resolved_base = base_path.resolve()
        if resolved_base == Path.cwd().resolve() or resolved_base.anchor == str(resolved_base):
            raise ValueError(f"Refusing to clean unsafe output folder: {base_path}")
        shutil.rmtree(base_path)

    for path in (train_defect, train_normal, test_defect, test_normal):
        path.mkdir(parents=True, exist_ok=True)

    source_path = Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Source dataset folder not found: {source_path}")

    for root, _, files in os.walk(source_path):
        root = Path(root)
        if not any(Path(name).suffix.lower() in IMAGE_EXTENSIONS for name in files):
            continue

        folder_name = root.name.lower()
        if "good" in folder_name or "normal" in folder_name:
            copy_images(root, train_normal, test_normal, test_size)
        else:
            copy_images(root, train_defect, test_defect, test_size)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare PCB train/test folders.")
    parser.add_argument("--source", default="pcb-defect-dataset")
    parser.add_argument("--output", default="data")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true", help="Delete existing output folder first.")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    prepare_dataset(args.source, args.output, args.test_size, args.clean)
    print(f"PCB dataset prepared in {args.output}")


if __name__ == "__main__":
    main()
