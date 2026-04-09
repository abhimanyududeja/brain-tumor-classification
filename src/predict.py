"""
Single-image inference for brain tumor classification.

Usage:
    python src/predict.py path/to/mri_image.jpg
    python src/predict.py path/to/mri_image.jpg --model models/brain_tumor_classifier.h5
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

MODEL_PATH = "models/brain_tumor_classifier.h5"
IMG_SIZE = (150, 150)
CLASS_LABELS = ["Glioma", "Meningioma", "No Tumor", "Pituitary Tumor"]


def predict_tumor(image_path, model_path=MODEL_PATH):
    """Load an MRI image and return predicted class with confidence."""
    model = load_model(model_path)

    img = load_img(image_path, target_size=IMG_SIZE)
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=-1)[0]
    confidence = predictions[0][predicted_class]

    return CLASS_LABELS[predicted_class], confidence, predictions[0]


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <image_path> [--model <model_path>]")
        sys.exit(1)

    image_path = sys.argv[1]
    model_path = MODEL_PATH
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        model_path = sys.argv[idx + 1]

    label, confidence, probs = predict_tumor(image_path, model_path)

    print(f"\nPredicted Class: {label}")
    print(f"Confidence:      {confidence:.4f}")
    print(f"\nClass Probabilities:")
    for i, cls in enumerate(CLASS_LABELS):
        print(f"  {cls:20s}: {probs[i]:.4f}")

    img = load_img(image_path, target_size=IMG_SIZE)
    plt.imshow(img)
    plt.title(f"Predicted: {label} ({confidence:.2%})")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
