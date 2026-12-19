# Face Mask Detection System

Real-time webcam face-mask detection prototype using **OpenCV**, **TensorFlow/Keras**, and **MobileNetV2** transfer learning.

## Overview

- `train.py` fine-tunes the last 20 layers of an ImageNet-pretrained `MobileNetV2` backbone for binary mask classification (`dataset/` with two class folders).
- `detect.py` detects faces via OpenCV's Haar Cascade classifier (`haarcascade_frontalface_default.xml`), crops the lower face region, runs inference using `model/mask_detector.keras`, saves violation snapshots to `violations/` with a cooldown, and triggers an optional audio alert (`alert.wav`).

## Tech Stack

- Python
- TensorFlow / Keras (`MobileNetV2`)
- OpenCV (`cv2`)
- NumPy
- `playsound`

## Folder Structure

```text
Face-Mask-Detection-System/
├── model/
│   └── mask_detector.keras              # Saved Keras model (~20 MB)
├── alert.wav                            # Alert sound for detected violations
├── detect.py                            # Real-time webcam inference script
├── haarcascade_frontalface_default.xml  # OpenCV face detector
├── requirements.txt
└── train.py                             # MobileNetV2 training script
```

## Setup & Installation

```bash
git clone https://github.com/Pratik4414/Face-Mask-Detection-System.git
cd Face-Mask-Detection-System
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

## Running Real-Time Detection

```bash
python detect.py
```

Press `q` to quit the webcam window.

## Training (Optional)

Place your labeled binary dataset under `dataset/` (two class subdirectories expected by Keras `flow_from_directory`), then run:

```bash
python train.py
```

Note: The training script uses data augmentation on the training split only and clean `mobilenet_v2.preprocess_input` preprocessing on the validation split (`seed=42`). No accuracy figure is published until evaluation metrics (precision, recall, confusion matrix) are recorded from a clean holdout test set.

## Limitations

- Uses a Haar Cascade face detector, which is less robust than modern CNN detectors under occlusion, extreme angles, or poor lighting.
- No training curves, confusion matrix, or standalone test-set evaluation report are included in the repository yet.
- `playsound` audio playback behavior can vary across OS platforms.
- Real-time webcam inference requires a local camera device and GUI environment.

## Future Improvements

- Add a dedicated evaluation script producing a confusion matrix, precision, recall, F1, and ROC-AUC on a held-out test split.
- Verify `class_indices` ordering explicitly during inference and training.
- Replace Haar Cascade with a stronger face detector (e.g., OpenCV DNN / MediaPipe).
- Add automated unit tests for preprocessing helpers.
