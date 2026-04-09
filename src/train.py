"""
Multi-Stage Brain Tumor Classification Using Deep Learning Models
=================================================================
Major Project - B.Tech CSE, SRM Institute of Science and Technology (2025)
Batch ID: CTB07619

Authors: Abhimanyu Dudeja, Adithya Sankar
Guide:   Dr. P. Saranya (Associate Professor, Dept. of Computing Technologies)
Published: Springer, ICRTC 2025

Classifies brain MRI scans into 4 categories:
    0 - Glioma
    1 - Meningioma
    2 - No Tumor
    3 - Pituitary Tumor

Dataset: Kaggle Brain Tumor MRI Dataset
    Training: 5,712 images | Testing: 1,311 images
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

# ==============================================================================
# Configuration
# ==============================================================================
TRAIN_DIR = "data/Training"
TEST_DIR = "data/Testing"

IMG_HEIGHT = 150
IMG_WIDTH = 150
IMG_CHANNELS = 3
INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = 4
INITIAL_LR = 0.0001

CLASS_LABELS = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


# ==============================================================================
# Data Loading with Augmentation
# ==============================================================================
def create_data_generators(train_dir, test_dir):
    """
    Create training and testing data generators.
    Training generator applies real-time augmentation to improve generalization.
    """
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
    )

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    return train_generator, test_generator


# ==============================================================================
# Model Architecture
# ==============================================================================
def build_model(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES, lr=INITIAL_LR):
    """
    Custom CNN architecture for multi-stage brain tumor classification.

    Architecture:
        3 convolutional blocks (Conv2D + BatchNorm + MaxPool)
        -> Flatten -> Dense(256) -> Dropout(0.5) -> Softmax(4)

    Total parameters: ~3.3M
    """
    model = Sequential()

    # Block 1: 32 filters
    model.add(Conv2D(32, (3, 3), activation="relu", input_shape=input_shape))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Block 2: 64 filters
    model.add(Conv2D(64, (3, 3), activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Block 3: 128 filters
    model.add(Conv2D(128, (3, 3), activation="relu"))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # Classification head
    model.add(Flatten())
    model.add(Dense(256, activation="relu"))
    model.add(Dropout(0.5))
    model.add(Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ==============================================================================
# Training
# ==============================================================================
def train_model(model, train_gen, test_gen, epochs=EPOCHS):
    """Train with EarlyStopping and learning rate scheduling."""
    early_stopping = EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    lr_scheduler = ReduceLROnPlateau(
        monitor="val_loss", factor=0.2, patience=3, min_lr=1e-6
    )

    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=test_gen,
        callbacks=[early_stopping, lr_scheduler],
    )

    return history


# ==============================================================================
# Evaluation
# ==============================================================================
def evaluate_model(model, test_gen, class_labels=CLASS_LABELS):
    """Full evaluation: accuracy, classification report, confusion matrix."""
    test_loss, test_accuracy = model.evaluate(test_gen)
    print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Loss:     {test_loss:.4f}\n")

    y_pred_probs = model.predict(test_gen)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_gen.classes

    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_labels))

    cm = confusion_matrix(y_true, y_pred)
    return y_pred_probs, y_pred, y_true, cm


# ==============================================================================
# Visualization
# ==============================================================================
def plot_training_history(history, save_path="results/training_curves.png"):
    """Plot training and validation accuracy/loss."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history["accuracy"], label="Training Accuracy")
    ax1.plot(history.history["val_accuracy"], label="Validation Accuracy")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(history.history["loss"], label="Training Loss")
    ax2.plot(history.history["val_loss"], label="Validation Loss")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved: {save_path}")


def plot_confusion_matrix(cm, class_labels=CLASS_LABELS, save_path="results/confusion_matrix.png"):
    """Confusion matrix heatmap."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_labels, yticklabels=class_labels,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved: {save_path}")


def plot_roc_curves(y_true, y_pred_probs, num_classes=NUM_CLASSES, save_path="results/roc_curves.png"):
    """Per-class ROC curves with AUC."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{CLASS_LABELS[i]} (AUC = {roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved: {save_path}")


def plot_precision_recall_curves(y_true, y_pred_probs, num_classes=NUM_CLASSES, save_path="results/precision_recall.png"):
    """Per-class precision-recall curves."""
    from sklearn.metrics import precision_recall_curve

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    plt.figure(figsize=(8, 6))
    for i in range(num_classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_pred_probs[:, i])
        plt.plot(recall, precision, label=f"{CLASS_LABELS[i]}")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved: {save_path}")


# ==============================================================================
# Main
# ==============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("Multi-Stage Brain Tumor Classification")
    print("CTB07619 | SRM Institute of Science and Technology")
    print("=" * 60)

    # 1. Load data
    train_gen, test_gen = create_data_generators(TRAIN_DIR, TEST_DIR)
    print(f"Classes found: {train_gen.class_indices}")

    # 2. Build model
    model = build_model()
    model.summary()

    # 3. Train
    history = train_model(model, train_gen, test_gen)

    # 4. Evaluate
    y_pred_probs, y_pred, y_true, cm = evaluate_model(model, test_gen)

    # 5. Visualize
    plot_training_history(history)
    plot_confusion_matrix(cm)
    plot_roc_curves(y_true, y_pred_probs)
    plot_precision_recall_curves(y_true, y_pred_probs)

    # 6. Save model
    os.makedirs("models", exist_ok=True)
    model.save("models/brain_tumor_classifier.h5")
    model.save("models/brain_tumor_classifier.keras")
    print("\nModel saved to models/")
