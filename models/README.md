# Models Directory

This folder stores trained model weights and result files.

## Files generated after training

| File | Size | Description |
|---|---|---|
| `efficientnet_skin.keras` | ~80 MB | Trained EfficientNetB0 weights |
| `densenet121_skin.keras` | ~115 MB | Trained DenseNet121 weights |
| `mobilenetv2_skin.keras` | ~55 MB | Trained MobileNetV2 weights |
| `results_efficientnet.json` | <1 KB | Metrics + thresholds (included in repo) |
| `results_densenet.json` | <1 KB | Metrics + thresholds (included in repo) |
| `results_mobilenet.json` | <1 KB | Metrics + thresholds (included in repo) |

## Why .keras files are not in the repository

GitHub has a 100 MB file size limit and a 1 GB repository size limit.
The three model files together are ~250 MB so they are excluded via `.gitignore`.

## How to get the model files

**Option 1 — Train yourself (recommended):**
Run the three training notebooks in order. Each notebook saves its model automatically
to this folder.

**Option 2 — Download pre-trained weights:**
Pre-trained weights will be uploaded to Google Drive / Hugging Face.
Link will be added here once available.

## Result files (included in repo)

The three `.json` files are small and included in the repository.
They contain AUC, F1, sensitivity, specificity, precision, confusion matrix values,
and optimal thresholds — everything needed to run `model_comparison.ipynb`
without re-training.
