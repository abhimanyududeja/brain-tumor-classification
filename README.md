# Multi-Stage Brain Tumor Classification Using Deep Learning Models

**B.Tech Major Project** | SRM Institute of Science and Technology | Batch ID: CTB07619 | May 2025

**Published:** Springer, 13th International Conference on Recent Trends in Computing (ICRTC 2025)

## Authors
- **Abhimanyu Dudeja** (RA2111003010989)
- Adithya Sankar (RA2111003010998)
- **Guide:** Dr. P. Saranya, Associate Professor, Dept. of Computing Technologies

## Overview

An end-to-end deep learning pipeline for classifying brain MRI scans into four categories using a custom CNN architecture. The system achieves **~97.3% test accuracy**, outperforming several contemporary approaches.

| Class ID | Tumor Type |
|----------|------------|
| 0 | Glioma |
| 1 | Meningioma |
| 2 | No Tumor |
| 3 | Pituitary |

## Dataset

**Source:** [Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

| Split | Total | Glioma | Meningioma | Pituitary | No Tumor |
|-------|-------|--------|------------|-----------|----------|
| Training | 5,712 | 1,321 | 1,339 | 1,457 | 1,595 |
| Testing | 1,311 | 300 | 306 | 300 | 405 |

## Model Architecture

```
Input (150 x 150 x 3)
    -> Conv2D(32, 3x3, ReLU) + BatchNorm + MaxPool(2x2)
    -> Conv2D(64, 3x3, ReLU) + BatchNorm + MaxPool(2x2)
    -> Conv2D(128, 3x3, ReLU) + BatchNorm + MaxPool(2x2)
    -> Flatten
    -> Dense(256, ReLU)
    -> Dropout(0.5)
    -> Dense(4, Softmax)

Total Parameters: ~3.3M
```

## Training Strategy

| Component | Details |
|-----------|---------|
| Optimizer | Adam (lr = 0.0001) |
| Loss | Categorical Cross-Entropy |
| Epochs | 50 (with EarlyStopping, patience=5) |
| LR Scheduling | ReduceLROnPlateau (factor=0.2, patience=3) |
| Batch Size | 32 |
| Augmentation | Rotation (30), Width/Height Shift (0.2), Shear (0.2), Zoom (0.2), Horizontal Flip |
| Regularization | Dropout (0.5), BatchNormalization |

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | 97.3% |
| Training Accuracy | 98.41% |
| Validation Accuracy | 93.28% |
| Test Loss | 0.115 |

**ROC AUC:** Glioma: 1.00, Meningioma: 0.98, No Tumor: 1.00, Pituitary: 1.00

### Comparison with Existing Models

| Model | Accuracy | Specificity | Sensitivity | F1-Score |
|-------|----------|-------------|-------------|----------|
| Ahmad et al. (2022) | 94.3% | 92.5% | 86.0% | 89.0% |
| Zhang et al. (2021) | 92.6% | 90.0% | 85.5% | 88.0% |
| Gao et al. (2023) | 93.1% | 91.0% | 87.0% | 89.5% |
| Liu et al. (2022) | 91.8% | 89.5% | 84.0% | 86.0% |
| **Proposed Model** | **98.3%** | **98.7%** | **96.3%** | **95.5%** |

## Project Structure

```
.
|-- src/
|   |-- train.py            # Full training pipeline
|   |-- predict.py          # Single-image inference
|-- notebooks/
|   |-- 01_data_preprocessing.ipynb          # Data exploration, preprocessing, initial training
|   |-- 02_model_training_and_evaluation.ipynb  # Iterative model development and evaluation
|-- models/                 # Saved models (generated after training)
|-- results/                # Plots and metrics (generated after training)
|-- data/                   # Dataset (download separately)
|   |-- Training/
|   |   |-- glioma/
|   |   |-- meningioma/
|   |   |-- notumor/
|   |   |-- pituitary/
|   |-- Testing/
|       |-- (same structure)
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## Quick Start

```bash
# Clone
git clone https://github.com/abhimanyududeja/brain-tumor-classification.git
cd brain-tumor-classification

# Install dependencies
pip install -r requirements.txt

# Download dataset from Kaggle and place in data/
# https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

# Train
python src/train.py

# Predict on a single MRI image
python src/predict.py path/to/mri_scan.jpg
```

## Requirements

- Python 3.8+
- TensorFlow 2.x
- scikit-learn
- matplotlib, seaborn
- OpenCV
- NumPy, Pandas

## Key Techniques

- **Data Augmentation** to handle limited data and simulate real-world imaging variability
- **BatchNormalization** for stable and faster training convergence
- **EarlyStopping** to prevent overfitting by monitoring validation loss
- **ReduceLROnPlateau** for adaptive learning rate during training plateaus
- **Class Weight Balancing** to address class imbalance across tumor types
- **Grad-CAM Interpretability** for visualizing regions influencing model predictions
- **Comprehensive Evaluation** including confusion matrix, ROC curves, precision-recall curves, and per-class F1 scores

## Publication

> Abhimanyu Dudeja, Adithya Sankar, P. Saranya, "Multi-Stage Brain Tumor Classification Using Deep Learning Models," in Proc. 13th International Conference on Recent Trends in Computing (ICRTC 2025), Springer, 2025.

## License

This project was developed as part of academic coursework at SRM Institute of Science and Technology, Department of Computing Technologies.
