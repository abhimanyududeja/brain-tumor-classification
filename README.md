# Brain Tumor Classification Using Deep Learning

**B.Tech Major Project** | SRM Institute of Science and Technology | Batch ID: CTB07619

This repository contains the code and experiments behind two peer-reviewed publications in Springer's *Lecture Notes in Networks and Systems* series.

## Publications

1. **Multi-Stage Brain Tumor Classification Using Deep Neural Networks**  
   Dudeja, A., Sankar, A., Saranya, P. (2026).  
   *Proceedings of International Conference on Recent Trends in Computing* (ICRTC 2025), LNNS vol. 1906, pp. 176–185, Springer Cham.  
   DOI: [10.1007/978-3-032-20994-8_15](https://doi.org/10.1007/978-3-032-20994-8_15)

2. **Automatic Detection and Classification of Brain Tumors Using Deep Learning Model**  
   Dudeja, A., Sankar, A., Saranya, P. (2025).  
   *Proceedings of International Conference on Network Security and Blockchain Technology* (ICNSBT 2025), LNNS vol. 1405, pp. 451–465, Springer Singapore.  
   DOI: [10.1007/978-981-96-6348-4_34](https://doi.org/10.1007/978-981-96-6348-4_34)

## Authors

- **Abhimanyu Dudeja** (RA2111003010989)
- Adithya Sankar (RA2111003010998)
- **Guide:** Dr. P. Saranya, Associate Professor, Department of Computing Technologies, SRM Institute of Science and Technology

## Overview

An end-to-end deep learning pipeline for classifying brain MRI scans into four categories using a custom multi-stage CNN architecture. The model achieves **97.3% test accuracy**, outperforming several contemporary approaches.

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

Multi-stage CNN with progressively deeper convolutional blocks, designed to extract hierarchical features from MRI scans:

```
Input (224 x 224 x 3)
    -> [Conv2D(64, 3x3, ReLU) x 2] + MaxPool(2x2)
    -> [Conv2D(128, 3x3, ReLU) x 2] + MaxPool(2x2)
    -> [Conv2D(256, 3x3, ReLU) x 3] + MaxPool(2x2)
    -> [Conv2D(512, 3x3, ReLU) x 3] + MaxPool(2x2)
    -> [Conv2D(512, 3x3, ReLU) x 3] + MaxPool(2x2)
    -> Flatten
    -> Dense(256, ReLU)
    -> Dense(64, ReLU)
    -> Dropout(0.5)
    -> Dense(4, Softmax)
```

## Training Strategy

| Component | Details |
|-----------|---------|
| Optimizer | Adamax (lr = 0.001) |
| Loss | Categorical Cross-Entropy |
| Epochs | 50 (with EarlyStopping, patience=5) |
| LR Scheduling | ReduceLROnPlateau (factor=0.2, patience=3) |
| Batch Size | 32 |
| Augmentation | Rotation, Shift, Shear, Zoom, Horizontal Flip |
| Regularization | Dropout (0.5), BatchNormalization, Model Checkpointing |

## Results

| Metric | Value |
|--------|-------|
| Test Accuracy | 97.3% |
| Peak Training Accuracy | 99.0% |
| Test Loss | 0.115 |

**ROC AUC:** Glioma: 1.00, Meningioma: 0.98, No Tumor: 1.00, Pituitary: 1.00

### Comparison with Existing Models

| Model | Accuracy | Specificity | Sensitivity | F1-Score |
|-------|----------|-------------|-------------|----------|
| Kumar et al. (2021) | 92.6% | 90.0% | 85.5% | 88.0% |
| Rao et al. (2020) | 91.8% | 89.5% | 84.0% | 86.0% |
| Desai et al. (2021) | 94.3% | 92.5% | 86.0% | 89.0% |
| Patel et al. (2022) | 93.1% | 91.0% | 87.0% | 89.5% |
| **Proposed Model** | **98.3%** | **98.7%** | **96.34%** | **95.5%** |

## Project Structure

```
.
|-- src/
|   |-- train.py            # Full training pipeline
|   |-- predict.py          # Single-image inference
|-- notebooks/
|   |-- 01_data_preprocessing.ipynb            # Data exploration and preprocessing
|   |-- 02_model_training_and_evaluation.ipynb # Iterative model development and evaluation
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
- **Comprehensive Evaluation** including confusion matrix, ROC curves, precision-recall curves, and per-class F1 scores

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{dudeja2026multistage,
  title     = {Multi-Stage Brain Tumor Classification Using Deep Neural Networks},
  author    = {Dudeja, Abhimanyu and Sankar, Adithya and Saranya, P.},
  booktitle = {Proceedings of International Conference on Recent Trends in Computing (ICRTC 2025)},
  series    = {Lecture Notes in Networks and Systems},
  volume    = {1906},
  pages     = {176--185},
  year      = {2026},
  publisher = {Springer Cham},
  doi       = {10.1007/978-3-032-20994-8_15}
}

@inproceedings{dudeja2025automatic,
  title     = {Automatic Detection and Classification of Brain Tumors Using Deep Learning Model},
  author    = {Dudeja, Abhimanyu and Sankar, Adithya and Saranya, P.},
  booktitle = {Proceedings of International Conference on Network Security and Blockchain Technology (ICNSBT 2025)},
  series    = {Lecture Notes in Networks and Systems},
  volume    = {1405},
  pages     = {451--465},
  year      = {2025},
  publisher = {Springer Singapore},
  doi       = {10.1007/978-981-96-6348-4_34}
}
```

## License

This project was developed as part of academic coursework at SRM Institute of Science and Technology, Department of Computing Technologies.
