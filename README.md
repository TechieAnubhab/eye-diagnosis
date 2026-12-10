# Retinal Eye Disease Classification & Grad-CAM Explainability

[![CI](https://github.com/TechieAnubhab/eye-diagnosis/actions/workflows/ci.yml/badge.svg)](https://github.com/TechieAnubhab/eye-diagnosis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

End-to-end deep learning pipeline for multi-class retinal fundus diagnosis across **4 clinical categories**:
- **Cataract**
- **Diabetic Retinopathy**
- **Glaucoma**
- **Normal**

Built with PyTorch transfer learning (`EfficientNet-B0`, `EfficientNet-B2`, `ResNet-50`, `ConvNeXt-Tiny`, `DenseNet-121`), leakage-proof SHA-256 deduplicated splits, automated fundus border cropping, clinical metrics (**Sensitivity, Specificity, Macro F1, OvR ROC-AUC**), and **Grad-CAM** visual explanations.

---

## Results (Held-Out Test Set — 633 Images)

Trained with `EfficientNet-B0` (`3` frozen-backbone head epochs + `4` fine-tuning epochs on CPU, `lr=1.5e-3`, `unfreeze_layers=3`) on the deduplicated [Eye Diseases Classification](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification) dataset (**4,217** raw images → **4,215** unique images after removing 2 cross-class exact-duplicate files):

| Metric | Score |
| :--- | :---: |
| **Overall Test Accuracy** | **90.36%** |
| **Macro F1-Score** | **90.23%** |
| **Weighted F1-Score** | **90.34%** |
| **Macro Precision** | **90.29%** |
| **Macro Recall (Sensitivity)** | **90.21%** |
| **Macro One-vs-Rest ROC-AUC** | **0.9855** |

### Per-Class Performance

| Class | Precision | Recall (Sensitivity) | Specificity | F1-Score | OvR ROC-AUC | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cataract** | 94.70% | 91.67% | 98.32% | 93.16% | 0.9917 | 156 |
| **Diabetic Retinopathy** | 95.29% | 98.18% | 98.29% | 96.72% | 0.9983 | 165 |
| **Glaucoma** | 85.62% | 82.78% | 95.64% | 84.18% | 0.9741 | 151 |
| **Normal** | 85.54% | 88.20% | 94.92% | 86.85% | 0.9781 | 161 |

---

## Visual Diagnostics & Explainability

### Training Curves
![Training Curves](plots/training_curves.png)

### Confusion Matrix & ROC Curves
| Confusion Matrix (Counts & Normalized %) | One-vs-Rest ROC Curves |
| :---: | :---: |
| ![Confusion Matrix](plots/confusion_matrix.png) | ![ROC Curves](plots/roc_curves.png) |

### Grad-CAM Explainability (Held-Out Test Samples)
| Cataract | Glaucoma |
| :---: | :---: |
| ![Cataract Grad-CAM](plots/gradcam/test_cataract.png) | ![Glaucoma Grad-CAM](plots/gradcam/test_glaucoma.png) |

| Normal | Diabetic Retinopathy |
| :---: | :---: |
| ![Normal Grad-CAM](plots/gradcam/test_normal.png) | ![Diabetic Retinopathy Grad-CAM](plots/gradcam/test_diabetic_retinopathy.png) |

> **Dataset Bias Note:** Grad-CAM reveals that on `diabetic_retinopathy`, the model partially attends to corner/border framing geometry because `gunavenkatdoddi/eye-diseases-classification` aggregates EyePACS-style clipped DR images with circular fundus crops from other sources. For stricter single-cohort clinical benchmarking without framing bias, consider adapting the loader to [ODIR-5K](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k) with patient-level grouped splitting.

---

## Project Structure

```text
eye-diagnosis/
├── .github/workflows/ci.yml              # GitHub Actions CI (pytest + notebook validation)
├── notebooks/
│   └── eye_disease_classification.ipynb  # Interactive end-to-end training & diagnostic notebook
├── plots/                                # Saved training curves, confusion matrix, ROC & Grad-CAM plots
├── src/
│   ├── __init__.py
│   ├── download_dataset.py               # Automatic download via kagglehub / Kaggle API / zip extraction
│   ├── dataset.py                        # FundusBorderCrop, image verification, SHA-256 deduplication & splits
│   ├── model.py                          # Multi-backbone builder, frozen-BN preservation & safe checkpoints
│   ├── train.py                          # Two-phase transfer learning with differential LR & cosine annealing
│   ├── evaluate.py                       # Clinical evaluation (Sensitivity, Specificity, OvR ROC-AUC)
│   └── predict.py                        # Single/batch inference + Grad-CAM explainability overlays
├── tests/
│   └── test_pipeline.py                  # Unit, integration & CLI smoke tests (synthetic fundus fixtures)
├── metrics.json                          # Held-out test evaluation metrics
├── training_history.json                 # Epoch-by-epoch loss, accuracy & validation Macro F1
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/TechieAnubhab/eye-diagnosis.git
cd eye-diagnosis
pip install -r requirements.txt
```

### 2. Download Dataset
Downloads the public Kaggle dataset (`gunavenkatdoddi/eye-diseases-classification`) into `data/raw/` via `kagglehub` (with fallback to `kaggle` API or manual `.zip`):
```bash
python src/download_dataset.py
```

### 3. Train Model
Two-phase transfer learning (frozen head training followed by reloading the best Phase 1 checkpoint and fine-tuning top backbone stages):
```bash
python src/train.py --model efficientnet_b0 --epochs-phase1 3 --epochs-phase2 4 --unfreeze-layers 3 --lr 1.5e-3
```
Supported backbones (`--model`): `efficientnet_b0`, `efficientnet_b2`, `resnet50`, `convnext_tiny`, `densenet121`.

### 4. Evaluate Saved Checkpoint
```bash
python src/evaluate.py --checkpoint models/eye_disease_model.pth
```

### 5. Predict + Generate Grad-CAM Overlay
```bash
python src/predict.py --image path/to/fundus_image.jpg --save-cam
```

### 6. Run Automated Test Suite
```bash
pytest -v
```

---

## License
Distributed under the [MIT License](LICENSE).
