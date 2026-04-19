# Setup Guide

## Prerequisites

- Python 3.9 or higher
- GPU recommended (NVIDIA with CUDA) — CPU works but training is very slow
- 8 GB RAM minimum, 16 GB recommended
- ~4 GB disk space for dataset

---

## Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/skin-cancer-xai.git
cd skin-cancer-xai
```

---

## Step 2 — Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

---

## Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

---

## Step 4 — Download the dataset

1. Go to [https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign)
2. Download and extract the archive
3. You will get two folders: `train/` and `test/`
4. Place them inside `data/` like this:

```
data/
├── train/
│   ├── benign/
│   └── malignant/
└── test/
    ├── benign/
    └── malignant/
```

---

## Step 5 — Update paths in notebooks

Open each notebook and update the **Configuration cell** at the top.

**For `01efficientnet_resplit_final.ipynb`:**
```python
ORIGINAL_TRAIN_DIR = r"your/path/to/data/train"
ORIGINAL_TEST_DIR  = r"your/path/to/data/test"
MODEL_DIR          = r"your/path/to/models"
TRAIN_DIR          = r"your/path/to/data/split/train"
TEST_DIR           = r"your/path/to/data/split/test"
```

**For `02densenet.ipynb` and `03mobilenet.ipynb`:**
```python
TRAIN_DIR = r"your/path/to/data/split/train"
TEST_DIR  = r"your/path/to/data/split/test"
MODEL_DIR = r"your/path/to/models"
```

**For `predict_xai.ipynb` and `predict_xai_extended.ipynb`:**
```python
MODEL_DIR  = r"your/path/to/models"
IMAGE_PATH = r"your/path/to/any/test/image.jpg"
```

---

## Step 6 — Run notebooks in order

```
1. 01efficientnet_resplit_final.ipynb   ← MUST run first (creates the resplit)
2. 02densenet.ipynb
3. 03mobilenet.ipynb
4. model_comparison.ipynb              ← requires all 3 results JSON files
5. predict_xai.ipynb                   ← requires all 3 saved .keras models
   or
   predict_xai_extended.ipynb          ← includes LIME + calibration
```

> **Important:** `01efficientnet_resplit_final.ipynb` creates the `split/train/` and
> `split/test/` folders automatically. You must run it at least once before running the
> DenseNet and MobileNet notebooks.

---

## Step 7 — Install LIME (for extended XAI notebook only)

```bash
pip install lime scikit-image
```

---

## Common Issues

### GPU not detected
```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```
If empty, install the appropriate CUDA toolkit from NVIDIA for your TensorFlow version.

### Out of memory
Reduce batch size in the Configuration cell:
```python
BATCH_SIZE = 8   # default is 16
```

### Resplit already exists warning
This is normal — the notebook checks if the split folder already exists and skips recreating it. Safe to ignore.

### Model file not found in predict notebook
Make sure you have run all three training notebooks first. Check that `MODEL_DIR` path is correct and contains `.keras` files and `.json` result files.
