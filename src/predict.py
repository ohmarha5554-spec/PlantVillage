"""
src/predict.py
Inference pipeline for raw leaf images:
- Preprocesses input image (resizing to 224x224, RGB validation, normalization)
- Runs neural network inference
- Returns top predicted class, confidence score, and top-5 probability distribution
- Measures and reports inference time and model memory footprint
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
from PIL import Image
import tensorflow as tf


class PlantDiseasePredictor:
    """Production-ready inference wrapper for plant disease classification."""

    def __init__(self, model_path: str = "models/plant_disease_model.keras", class_names_path: str = "models/class_names.json"):
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self.model = None
        self.class_names = []
        self._load()

    def _load(self):
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
        if not self.class_names_path.exists():
            raise FileNotFoundError(f"Class names mapping not found at {self.class_names_path}")

        print(f"Loading model from {self.model_path}...")
        self.model = tf.keras.models.load_model(str(self.model_path))

        with open(self.class_names_path, "r") as f:
            self.class_names = json.load(f)

    def preprocess_image(self, image_input: str or Image.Image, target_size=(224, 224)) -> np.ndarray:
        """Preprocesses input image into a standardized 4D batch tensor."""
        if isinstance(image_input, (str, Path)):
            img = Image.open(image_input)
        else:
            img = image_input

        # Convert to RGB if needed (handling grayscale or RGBA)
        if img.mode != "RGB":
            img = img.convert("RGB")

        img = img.resize(target_size, Image.Resampling.BILINEAR)
        img_arr = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(img_arr, axis=0)

    def predict(self, image_input: str or Image.Image, top_k: int = 5) -> Dict[str, Any]:
        """Runs inference and returns predictions, confidences, and latency."""
        tensor = self.preprocess_image(image_input)

        start_time = time.perf_counter()
        probabilities = self.model.predict(tensor, verbose=0)[0]
        inference_time_ms = (time.perf_counter() - start_time) * 1000.0

        top_indices = np.argsort(probabilities)[::-1][:top_k]

        predictions = []
        for idx in top_indices:
            label = self.class_names[idx] if idx < len(self.class_names) else f"Class_{idx}"
            prob = float(probabilities[idx])
            predictions.append({
                "class_index": int(idx),
                "class_name": label,
                "confidence": prob
            })

        top_prediction = predictions[0]
        # Health status check
        is_healthy = "healthy" in top_prediction["class_name"].lower()

        # Model file size
        model_size_mb = self.model_path.stat().st_size / (1024 * 1024)

        return {
            "predicted_class": top_prediction["class_name"],
            "confidence": top_prediction["confidence"],
            "is_healthy": is_healthy,
            "inference_time_ms": round(inference_time_ms, 2),
            "model_size_mb": round(model_size_mb, 2),
            "top_k": predictions
        }


def main():
    parser = argparse.ArgumentParser(description="PlantVillage Inference Script")
    parser.add_argument("--image", type=str, required=True, help="Path to leaf image")
    parser.add_argument("--model", type=str, default="models/plant_disease_model.keras", help="Path to saved model")
    parser.add_argument("--class-names", type=str, default="models/class_names.json", help="Path to class names JSON")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions to display")
    args = parser.parse_args()

    predictor = PlantDiseasePredictor(model_path=args.model, class_names_path=args.class_names)
    results = predictor.predict(args.image, top_k=args.top_k)

    print("\n================ PREDICTION RESULTS ================")
    print(f"Image:          {args.image}")
    print(f"Diagnosis:      {results['predicted_class']}")
    print(f"Confidence:     {results['confidence']:.2%}")
    print(f"Health Status:  {'HEALTHY' if results['is_healthy'] else 'DISEASE DETECTED'}")
    print(f"Latency:        {results['inference_time_ms']} ms")
    print(f"Model Size:     {results['model_size_mb']} MB")
    print("\nTop-K Predictions:")
    for i, pred in enumerate(results["top_k"], 1):
        print(f"  {i}. {pred['class_name']}: {pred['confidence']:.2%}")
    print("====================================================\n")


if __name__ == "__main__":
    main()
