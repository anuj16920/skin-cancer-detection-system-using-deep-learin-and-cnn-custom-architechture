"""
predict_single.py
-----------------
Test the trained model on a single image.

Usage:
    python predict_single.py --image path/to/image.jpg
"""

import os
import sys
import argparse
import numpy as np
import tensorflow as tf
from PIL import Image

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.model import build_model


def load_and_preprocess_image(image_path, img_size=224):
    """Load and preprocess a single image."""
    # Load image
    img = Image.open(image_path)
    img = img.convert('RGB')  # Ensure RGB
    
    # Resize
    img = img.resize((img_size, img_size))
    
    # Convert to array
    img_array = np.array(img, dtype=np.float32)
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def predict_image(model_path, image_path, use_focal=True):
    """Predict class for a single image."""
    
    print(f"\n[Predict] Loading model from {model_path} ...")
    
    # Rebuild model architecture
    model = build_model(
        img_size=224,
        dropout_1=0.5,
        dropout_2=0.3,
        use_focal=use_focal,
        learning_rate=1e-4,
        freeze_base=False,
    )
    
    # Load weights
    model.load_weights(model_path)
    print("[Predict] Model loaded successfully!")
    
    # Load and preprocess image
    print(f"\n[Predict] Loading image: {image_path}")
    img = load_and_preprocess_image(image_path)
    
    # Make prediction
    print("[Predict] Running prediction ...")
    prediction = model.predict(img, verbose=0)
    probability = prediction[0][0]
    
    # Interpret result
    class_name = "Malignant" if probability > 0.5 else "Benign"
    confidence = probability if probability > 0.5 else (1 - probability)
    
    # Display results
    print("\n" + "="*60)
    print("PREDICTION RESULT")
    print("="*60)
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Prediction: {class_name}")
    print(f"Confidence: {confidence*100:.2f}%")
    print(f"Raw probability (Malignant): {probability:.4f}")
    print("="*60 + "\n")
    
    return class_name, confidence, probability


def main():
    parser = argparse.ArgumentParser(
        description="Test trained model on a single image"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the image file"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/best_model.h5",
        help="Path to model weights (default: models/best_model.h5)"
    )
    parser.add_argument(
        "--use_focal",
        action="store_true",
        help="Use Focal Loss (must match training configuration)"
    )
    
    args = parser.parse_args()
    
    # Check if files exist
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        sys.exit(1)
    
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print("Make sure training is complete and model is saved.")
        sys.exit(1)
    
    # Run prediction
    predict_image(args.model, args.image, args.use_focal)


if __name__ == "__main__":
    main()
