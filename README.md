# Wheat Plant Disease Detection — TensorFlow Lite

<p align="center">
  <strong>Train on your machine. Run on Raspberry Pi 3.</strong><br/>
  Lightweight MobileNetV2 → optimized TFLite (including INT8) for edge inference.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-2.10%2B-orange?style=flat-square" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/TFLite-edge-green?style=flat-square" alt="TFLite" />
  <img src="https://img.shields.io/badge/Target-Raspberry%20Pi%203-lightgrey?style=flat-square" alt="Raspberry Pi" />
</p>

---

## What this project is

A small, focused workflow for **classifying wheat leaf / crop imagery** into disease (and healthy) categories. The training pipeline lives in a Jupyter notebook; deployment uses **TensorFlow Lite** so you can run inference on constrained hardware such as **Raspberry Pi 3 (1 GB RAM)** without installing full TensorFlow on the device.

This repository is intentionally minimal: **notebook + inference script + label list + requirements** — no heavy framework beyond what you need to train and export.

---

## Highlights

| Area | Details |
|------|---------|
| **Model** | MobileNetV2 (ImageNet weights), `alpha=0.35`, input **128×128** — tuned for size and speed on Pi 3 |
| **Training** | Transfer learning (frozen base → fine-tune), augmentations, validation split from train |
| **Export** | `wheat_disease_model.tflite` (optimized float) + **`wheat_disease_model_int8.tflite`** (recommended on Pi 3; falls back to float16 if INT8 conversion fails) |
| **Edge runtime** | `tflite-runtime` + `inference.py` — USB webcam or Pi Camera support |
| **Classes** | 15 labels (see [Class labels](#class-labels)) |

---

## Repository layout

```
TFLITE/
├── improvedwheatplantdiseases.ipynb   # End-to-end training, eval, TFLite export
├── inference.py                     # Raspberry Pi–friendly TFLite inference CLI
├── labels.txt                       # Class names (one per line); generated/used with the model
├── requirements.txt                 # Python deps for training (PC / laptop)
└── README.md                        # You are here
```

After you run the notebook, you will typically also have (not committed by default):

- `wheat_disease_model.keras` — best Keras checkpoint  
- `wheat_disease_model.tflite` — default optimized TFLite  
- `wheat_disease_model_int8.tflite` — **preferred** for Pi 3 when INT8 export succeeds  
- `training_history.png`, `confusion_matrix.png` — optional diagnostics  

---

## Training notebook

**File:** `improvedwheatplantdiseases.ipynb` — the **main training and export artifact** for the project. Everything from data loading through TFLite verification and regenerating the Pi inference script is orchestrated here. Run it from the **repository root** (`TFLITE/`) so paths like `Images/data/train` resolve correctly.

### What it does (one paragraph)

The notebook trains a **MobileNetV2** classifier on folder-based image data, uses **Keras `ImageDataGenerator`** with augmentation and a **20% validation split** taken from the training directory, applies a **two-phase** schedule (frozen backbone → partial unfreeze and fine-tune), evaluates on a **custom test loader** that maps each class to the `*_test` folders under `Images/data/test`, exports **TensorFlow Lite** models (default optimized float plus **INT8** with representative calibration, with a **float16 fallback** if full INT8 conversion fails), **verifies** TFLite accuracy against the Keras model, and **writes `labels.txt` plus `inference.py`** for deployment on Raspberry Pi 3.

### Section map (run order)

| # | Section | Purpose |
|---|---------|---------|
| 1 | **Setup and Configuration** | Imports (`tensorflow`, `keras`, `sklearn`, `matplotlib`, `seaborn`, …), prints TF version and GPU availability |
| 2 | **Explore Dataset** | Lists classes under `Images/data/train` and image counts per class |
| 3 | **Data Preprocessing and Augmentation** | `ImageDataGenerator` (rescale + augment), `flow_from_directory` for train/validation subsets; sample image grid |
| 4 | **Build Model** | MobileNetV2 (`alpha=0.35`), GAP + dense head; `labels.txt` written from `class_indices` order |
| 5 | **Train Model** | Callbacks (`EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint` → `wheat_disease_model.keras`); phase 1 head training, phase 2 fine-tuning; training/validation loss and accuracy plots |
| 6 | **Evaluate on Test Set** | Reloads best `.keras` model; `load_test_data()` for `Images/data/test`; classification report and **seaborn** confusion matrix heatmap |
| 7 | **Convert to TensorFlow Lite** | `TFLiteConverter`: default optimized `.tflite`, then INT8 path with `representative_dataset` (fallback saves float16 to the INT8 filename if needed) |
| 8 | **Verify TFLite Model** | Compares standard and INT8 (if present) accuracy on the test set; sample prediction checks |
| 9 | **Files for Raspberry Pi 3 Deployment** | Summarizes which artifacts to copy to the Pi |
| 10 | **Raspberry Pi 3 Inference Code** | Embeds and writes **`inference.py`** to disk (overwrites the repo file when this cell is executed) |
| — | **Summary** | Markdown recap: `scp`, Pi dependencies, CLI usage |

### Outputs produced by the notebook

| Output | Description |
|--------|-------------|
| `labels.txt` | One class name per line, order aligned with the model’s softmax index |
| `wheat_disease_model.keras` | Best checkpoint by validation accuracy |
| `wheat_disease_model.tflite` | TFLite with `Optimize.DEFAULT` |
| `wheat_disease_model_int8.tflite` | INT8 (preferred on Pi 3) or fallback quantization |
| `training_history.png` / `confusion_matrix.png` | Figures saved during training and evaluation |
| `inference.py` | Regenerated when you run the inference-export cell |

### Tips

- Run cells **sequentially**; later cells assume earlier ones have created `model`, `X_test`, `y_test`, and paths.  
- Training time depends on your CPU/GPU and dataset size; **EarlyStopping** may finish before the maximum epoch budget.  
- If you only need to refresh labels or the export script, still ensure the training and evaluation cells have been run at least once in the current session (or load a saved `.keras` model and adjust cells accordingly).

---

## Dataset layout (expected)

The notebook expects images under **`Images/data/`** (relative to the project root):

| Split | Path | Notes |
|--------|------|--------|
| **Train** | `Images/data/train/<ClassName>/` | One subfolder per class; `.png` / `.jpg` / `.jpeg` |
| **Test** | `Images/data/test/<folder>_test/` | e.g. `aphid_test`, `leaf_blight_test` — names derived from class labels |
| **Valid** (optional) | `Images/data/valid/` | Notebook primarily uses a **20% validation split from train** |

> **Tip:** Large image folders are often listed in `.gitignore`. Keep your dataset locally or in object storage; document how you obtained it in your own fork if you publish one.

---

## Class labels

These names match `labels.txt` and the training directory class names:

1. Aphid  
2. Black Rust  
3. Blast  
4. Brown Rust  
5. Common Root Rot  
6. Fusarium Head Blight  
7. Healthy  
8. Leaf Blight  
9. Mildew  
10. Mite  
11. Septoria  
12. Smut  
13. Stem fly  
14. Tan spot  
15. Yellow Rust  

---

## Quick start — train and export (PC / laptop)

### 1. Environment

```bash
cd TFLITE
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
```

### 2. Open the notebook

Open **`improvedwheatplantdiseases.ipynb`** in Jupyter, VS Code, or Cursor, set the working directory to the **project root**, and run cells **top to bottom**. For a full walkthrough of every section and file it writes, see the **[Training notebook](#training-notebook)** section above.

### 3. Install training dependencies

From `requirements.txt`:

- `tensorflow`  
- `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `pillow`  

If you see `ModuleNotFoundError` (e.g. missing `seaborn`), run:

```bash
pip install seaborn
```

---

## Deploy on Raspberry Pi 3 (1 GB)

### Copy artifacts

Copy at least:

- `wheat_disease_model_int8.tflite` (recommended) **or** `wheat_disease_model.tflite`  
- `labels.txt`  
- `inference.py`  

Example with `scp` (replace host and paths):

```bash
scp wheat_disease_model_int8.tflite labels.txt inference.py pi@raspberrypi.local:~/wheat_detector/
```

### Install runtime (lightweight)

On the Pi:

```bash
sudo apt update
sudo apt install -y python3-pip libatlas-base-dev
pip3 install --user tflite-runtime numpy pillow
```

Optional cameras:

```bash
pip3 install --user opencv-python-headless   # USB webcam
pip3 install --user picamera2              # Pi Camera Module
```

### Run inference

```bash
cd ~/wheat_detector

# Single image
python3 inference.py --image path/to/leaf.jpg

# USB camera — press c to capture, q to quit
python3 inference.py --camera

# Pi Camera Module
python3 inference.py --picamera
```

Default model path in `inference.py` is **`wheat_disease_model_int8.tflite`**. Override with `--model path/to/model.tflite`.

### Practical expectations (Pi 3)

- Prefer **INT8** TFLite for smaller footprint and faster CPU inference.  
- Typical latency is often on the order of **hundreds of milliseconds per frame** depending on OS load, SD card, and threading — profile on your exact Pi.  
- Close desktop/GUI tasks if you are memory‑pressed; SSH + headless is usually smoother on **1 GB** systems.

---

## Configuration knobs (notebook)

You can adjust these in the configuration cell without changing the rest of the pipeline:

| Variable | Role |
|----------|------|
| `IMG_SIZE` | Input resolution (default `(128, 128)`) |
| `ALPHA` | MobileNetV2 width multiplier (default `0.35`) |
| `BATCH_SIZE` | Training batch (default `16`) |
| `TRAIN_DIR` / `TEST_DIR` | Dataset roots |

---

## Troubleshooting

| Symptom | What to try |
|---------|-------------|
| `No module named 'seaborn'` | `pip install seaborn` (or install everything from `requirements.txt`) |
| INT8 conversion errors | Notebook falls back to float16 into the same `*_int8` filename in some branches — use `--model` to point at `wheat_disease_model.tflite` if needed |
| Wrong class on Pi | Ensure `labels.txt` order matches training `class_indices` from the notebook run that produced the model |
| Camera fails on Pi | Install `opencv-python-headless` or `picamera2`; check `v4l2` / camera enable in `raspi-config` |

---

## Roadmap ideas

- Add a `LICENSE` file and dataset attribution if you redistribute data.  
- Wire CI to smoke-test `inference.py` with a tiny dummy TFLite model.  
- Add optional CoreML / ONNX export if you target other edge platforms.

---

## Disclaimer

Automated plant disease detection can **assist** agronomy workflows; it is **not** a substitute for expert inspection, laboratory diagnosis, or regulated agricultural advice. Validate accuracy on **your** fields, cameras, and growing conditions before relying on it in production.

---

## Acknowledgements

- **TensorFlow** and **Keras** for training and conversion APIs.  
- **MobileNetV2** architecture (MobileNetV2: Inverted Residuals and Linear Bottlenecks, Sandler et al.).  

If this project helped your coursework or farm tooling, consider starring the repo and citing your data source in the README of your fork.
