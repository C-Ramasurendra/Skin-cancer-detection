# Explainable Deep Learning Models for Skin Cancer Diagnosis

> A comparative study of **EfficientNetB0**, **DenseNet121**, and **MobileNetV2** for binary dermoscopic image classification (Benign vs Malignant) with **Grad-CAM** and **LIME** explainability.

---

## Results at a Glance

| Model | AUC | F1 | Sensitivity | Specificity | False Negatives |
|---|---|---|---|---|---|
| **EfficientNetB0** ⭐ | **0.9984** | **0.983** | **98.7%** | 97.9% | **7** |
| DenseNet121 | 0.9974 | 0.973 | 96.3% | 98.3% | 20 |
| MobileNetV2 | **0.9992** | 0.983 | 97.2% | **99.4%** | 15 |

> ⭐ **EfficientNetB0 recommended for clinical use** — fewest missed cancers (7/541)

---

## Project Structure

```
skin-cancer-xai/
│
├── notebooks/
│   ├── 01efficientnet_resplit_final.ipynb   # EfficientNetB0 training
│   ├── 02densenet.ipynb                     # DenseNet121 training
│   ├── 03mobilenet.ipynb                    # MobileNetV2 training
│   ├── model_comparison.ipynb               # Compare all 3 models
│   ├── predict_xai.ipynb                    # Grad-CAM prediction
│   └── predict_xai_extended.ipynb           # LIME + calibration + bucketing
│
├── models/                                  # Saved .keras files (not in repo — see below)
│   ├── efficientnet_skin.keras
│   ├── densenet121_skin.keras
│   ├── mobilenetv2_skin.keras
│   ├── results_efficientnet.json
│   ├── results_densenet.json
│   └── results_mobilenet.json
│
├── data/                                    # Dataset (not in repo — see below)
│   ├── split/
│   │   ├── train/
│   │   │   ├── benign/
│   │   │   └── malignant/
│   │   └── test/
│   │       ├── benign/
│   │       └── malignant/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Key Contributions

### 1. Domain Shift Detection and Fix
The original Kaggle dataset had a **critical domain shift** between the train and test folders — images came from two different clinical environments. This caused every model to achieve only ~50% malignant recall (random guessing).

**Fix:** All 5,408 images were merged and randomly resplit 80/20 using a fixed seed.

| Metric | Before Fix | After Fix |
|---|---|---|
| Channel mean difference | 47 units | ≤ 5.5 units |
| Malignant recall (all models) | ~50% | 96–99% |

### 2. Dual XAI (Grad-CAM + LIME)
- **Grad-CAM** — spatial heatmap showing which region of the image the model focused on
- **LIME** — superpixel-level attribution showing exactly which patches drove the prediction

### 3. Model Calibration
All three models achieved Brier scores below 0.05 (good calibration) — predicted probabilities can be trusted clinically.

### 4. Confidence Bucketing
Five-zone clinical decision system:

| P(Malignant) | Action |
|---|---|
| 0.00 – 0.10 | Very high confidence benign — routine follow-up |
| 0.10 – 0.40 | High confidence benign — repeat in 3–6 months |
| 0.40 – 0.60 | **Uncertain — refer to specialist** |
| 0.60 – 0.90 | High confidence malignant — biopsy recommended |
| 0.90 – 1.00 | Very high confidence malignant — urgent referral |

---

## Dataset

**Source:** [Skin Cancer: Malignant vs. Benign — Kaggle](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign)

| Split | Benign | Malignant | Total |
|---|---|---|---|
| Train | 2,163 | 2,163 | 4,326 |
| Test | 541 | 541 | 1,082 |
| **Total** | **2,704** | **2,704** | **5,408** |

> **Note:** The dataset is not included in this repository. Download from Kaggle and place in `data/` as shown in the structure above. Run `01efficientnet_resplit_final.ipynb` first — it automatically handles the resplit.

---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/your-username/skin-cancer-xai.git
cd skin-cancer-xai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download dataset
Download from [Kaggle](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign) and place the original `train/` and `test/` folders inside `data/`.

### 4. Update paths
In each notebook, update the path variables at the top of the Configuration cell:
```python
ORIGINAL_TRAIN_DIR = r"your/path/to/data/train"
ORIGINAL_TEST_DIR  = r"your/path/to/data/test"
MODEL_DIR          = r"your/path/to/models"
```

### 5. Run notebooks in order
```
01efficientnet_resplit_final.ipynb   ← run first (creates the resplit)
02densenet.ipynb
03mobilenet.ipynb
model_comparison.ipynb
predict_xai.ipynb  OR  predict_xai_extended.ipynb
```

---

## Model Architecture (all three models)

```
Input (224×224×3)
        ↓
Pre-trained Base (ImageNet weights, top removed)
  Last 23–30 layers unfrozen | BatchNorm layers kept frozen
        ↓
GlobalAveragePooling2D
        ↓
BatchNormalization
        ↓
Dropout(0.5)
        ↓
Dense(128, ReLU, L2=1e-3)
        ↓
Dropout(0.5)
        ↓
Dense(1, Sigmoid)  →  P(Malignant)
```

**Training config (identical for all models):**
- Loss: Binary cross-entropy with label smoothing = 0.1
- Optimiser: Adam
- EarlyStopping: patience = 10 on val_AUC
- ReduceLROnPlateau: patience = 5, factor = 0.5
- Input: raw 0–255 pixels for EfficientNetB0 | preprocess_input for DenseNet121 & MobileNetV2

---

## Preprocessing Note

> ⚠️ **EfficientNetB0** has **internal rescaling layers**. Do NOT apply `preprocess_input` externally — it causes double normalisation and drops malignant recall to ~50%.

---

## Requirements

See `requirements.txt` for full list. Core dependencies:

- tensorflow >= 2.12
- scikit-learn
- matplotlib
- seaborn
- lime
- scikit-image
- numpy
- pandas

---

## Authors

C. Rama Surendra · J. Neveen Kumar · P. Maheswar · K. Hemanth Kumar · P. Harshita

Department of Computer Science and Engineering – Data Science  
Madanapalle Institute of Technology and Science, India

---

## Citation

If you use this code or methodology, please cite:

```
C. Rama Surendra et al., "Explainable Deep Learning Models for Skin Cancer Diagnosis:
A Comparative Study of EfficientNetB0, DenseNet121, and MobileNetV2,"
IEEE Conference, 2024.
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
