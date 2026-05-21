# AI PCB Defect Detection

This project is a small visual quality control pipeline for PCB images. It uses a MobileNetV2 transfer learning model to classify a board image as either `PASS` or `DEFECT`, then adds practical tools around that model: dataset preparation, augmentation demos, learning curves, single-image prediction, Grad-CAM heatmaps, and live webcam inference.

The idea is to keep the workflow close to what an industrial inspection prototype would need: prepare images, train a lightweight model, check how it learned, explain where it is looking, and run predictions in real time.

## What This Project Does

- Prepares a PCB dataset into `train` and `test` folders
- Trains a binary classifier using MobileNetV2 transfer learning
- Applies data augmentation during training
- Saves training and validation accuracy/loss plots
- Predicts `PASS` or `DEFECT` for a single PCB image
- Generates Grad-CAM overlays to show important image regions
- Runs live webcam inference with FPS display

## Project Structure

```text
.
|-- prepare_data.py              # Builds the data/train and data/test folders
|-- train.py                     # Trains the MobileNetV2 classifier
|-- predict.py                   # Runs prediction on one image
|-- webcam.py                    # Runs real-time webcam prediction
|-- gradcam.py                   # Creates Grad-CAM heatmap overlays
|-- week1_augmentation_demo.py   # Saves an augmentation visualization grid
|-- utils.py                     # Shared image preprocessing helpers
|-- requirements.txt             # Python dependencies
|-- model/
|   `-- model.h5                 # Saved trained model
`-- outputs/                     # Generated plots and demo images, ignored by Git
```

The dataset folders are intentionally ignored by Git, so large image files do not get uploaded.

## Dataset Layout

After preparing the dataset, the project expects this structure:

```text
data/
  train/
    defect/
    normal/
  test/
    defect/
    normal/
```

`defect` images are treated as defective PCB samples. `normal` images are treated as passing PCB samples.

## Setup

Install the required packages:

```bash
pip install -r requirements.txt
```

If TensorFlow takes a little while to install or prints CPU optimization messages while running, that is normal.

## How To Run

For a full project check, run the files in this order. This covers the work from Week 1 to Week 4.

### Week 1: Dataset Preparation and Augmentation

Prepare the dataset:

```bash
python prepare_data.py --source pcb-defect-dataset --output data --clean
```

Create the Week 1 augmentation demo:

```bash
python week1_augmentation_demo.py
```

This saves an augmentation grid at:

```text
outputs/augmentation_demo.png
```

It shows the original PCB image along with augmented versions using rotation, zoom, horizontal flip, and brightness changes.

### Week 2: Transfer Learning and Training Curves

Train the model:

```bash
python train.py --epochs 5
```

This trains a MobileNetV2 transfer learning model and saves:

```text
model/model.h5
outputs/plots/accuracy.png
outputs/plots/loss.png
```

The model is trained as a binary classifier:

```text
defect -> DEFECT
normal -> PASS
```

### Week 3: Prediction and Grad-CAM Interpretability

Run prediction on one image:

```bash
python predict.py data/test/defect/example.jpg
```

If no image path is given, `predict.py` automatically picks the first image it finds inside `data/test`.

Generate a Grad-CAM overlay:

```bash
python gradcam.py data/test/defect/example.jpg
```

This saves:

```text
outputs/gradcam_overlay.jpg
```

The overlay helps show which image regions influenced the model prediction.

### Week 4: Real-Time Webcam Inference

Run real-time webcam inference:

```bash
python webcam.py
```

Press `Esc` to close the webcam window.

The webcam window displays the live `PASS` or `DEFECT` prediction and the current FPS.

## Quick Demo Commands

If the dataset is already prepared and `model/model.h5` already exists, these commands are enough to demonstrate the project:

```bash
python week1_augmentation_demo.py
python predict.py
python gradcam.py
python webcam.py
```

To fully regenerate the trained model and plots, run:

```bash
python train.py --epochs 5
```

## Generated Outputs

- Trained model: `model/model.h5`
- Accuracy plot: `outputs/plots/accuracy.png`
- Loss plot: `outputs/plots/loss.png`
- Augmentation demo: `outputs/augmentation_demo.png`
- Grad-CAM overlay: `outputs/gradcam_overlay.jpg`

`outputs/` is ignored by Git because these files are generated while running the project.

## Internship Requirement Mapping

- Week 1: `week1_augmentation_demo.py` shows rotation, zoom, flip, and brightness augmentation.
- Week 2: `train.py` trains MobileNetV2 and saves learning curves.
- Week 3: `gradcam.py` creates a heatmap overlay for model interpretability.
- Week 4: `webcam.py` performs real-time PASS/DEFECT detection with FPS display.

## Notes

The model uses class weights during training because PCB datasets can easily become imbalanced, especially when there are many more defect images than normal images. The inference scripts also use shared preprocessing from `utils.py`, so webcam, prediction, and Grad-CAM all feed images to the model in the same format.

This is still a prototype, not a certified inspection system. For real deployment, it would need a larger balanced dataset, more evaluation metrics, controlled lighting, and testing on actual production images.
