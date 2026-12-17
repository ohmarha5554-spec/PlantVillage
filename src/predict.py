"""
src/predict.py
Owner: Mohamed Yasser Mohamed (24100631) — Role 6: Evaluation & Deployment Engineer
Work Package: Single-entry-point inference pipeline on raw leaf images, reusing
src.data.preprocess_pil_image (Adham Mohamed Waheed) with latency & model size reporting.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import preprocess_pil_image
import src.models  # noqa: F401 - ensures custom ImageNetPreprocessLayer is registered


class PlantDiseasePredictor:
    """Production-ready inference wrapper for PlantVillage disease classification."""

    def __init__(
        self,
        model_path: Union[str, Path] = "models/plant_disease_model.keras",
        class_names_path: Union[str, Path] = "models/class_names.json",
        preprocessing_config_path: Union[str, Path] = "models/preprocessing_config.json",
    ):
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self.preprocessing_config_path = Path(preprocessing_config_path)
        self.model = None
        self.interpreter = None
        self._tflite_input = None
        self._tflite_output = None
        self.is_tflite: bool = self.model_path.suffix.lower() == ".tflite"
        self.class_names: List[str] = []
        self.target_size: Tuple[int, int] = (224, 224)
        self.model_size_mb: float = 0.0
        self._load()

    def _load(self) -> None:
        """Loads the serialized .keras or .tflite model, preprocessing metadata, and class names."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found at {self.model_path}")
        if not self.class_names_path.exists():
            raise FileNotFoundError(f"Class names mapping not found at {self.class_names_path}")

        if self.preprocessing_config_path.exists():
            with open(self.preprocessing_config_path, "r", encoding="utf-8") as f:
                prep_cfg = json.load(f)
            img_size = prep_cfg.get("image_size")
            if isinstance(img_size, list) and len(img_size) == 2:
                self.target_size = (int(img_size[0]), int(img_size[1]))

        import tensorflow as tf

        print(f"Loading model from {self.model_path}...")
        if self.is_tflite:
            self.interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
            self.interpreter.allocate_tensors()
            self._tflite_input = self.interpreter.get_input_details()[0]
            self._tflite_output = self.interpreter.get_output_details()[0]
            in_shape = self._tflite_input["shape"]
            if len(in_shape) >= 3 and in_shape[1] and in_shape[2]:
                self.target_size = (int(in_shape[1]), int(in_shape[2]))
        else:
            self.model = tf.keras.models.load_model(str(self.model_path))
            if len(self.model.input_shape) >= 3 and self.model.input_shape[1] and self.model.input_shape[2]:
                self.target_size = (int(self.model.input_shape[1]), int(self.model.input_shape[2]))

        with open(self.class_names_path, "r", encoding="utf-8") as f:
            self.class_names = json.load(f)
        self.model_size_mb = round(self.model_path.stat().st_size / (1024 * 1024), 2)

    def preprocess_image(
        self,
        image_input: Union[str, Path, Image.Image],
        target_size: Tuple[int, int] | None = None
    ) -> np.ndarray:
        """Applies the shared training preprocessing pipeline to a raw leaf image."""
        size = target_size or self.target_size
        return preprocess_pil_image(image_input, target_size=size, add_batch_dim=True)

    def _format_prediction(
        self,
        probabilities: np.ndarray,
        inference_time_ms: float,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Formats a single probability vector into a structured diagnosis dictionary."""
        effective_top_k = max(1, min(int(top_k), len(probabilities)))
        top_indices = np.argsort(probabilities)[::-1][:effective_top_k]

        predictions = []
        for idx in top_indices:
            label = self.class_names[idx] if idx < len(self.class_names) else f"Class_{idx}"
            predictions.append({
                "class_index": int(idx),
                "class_name": label,
                "confidence": float(probabilities[idx]),
            })

        top_prediction = predictions[0]
        return {
            "predicted_class": top_prediction["class_name"],
            "confidence": top_prediction["confidence"],
            "is_healthy": "healthy" in top_prediction["class_name"].lower(),
            "inference_time_ms": round(float(inference_time_ms), 2),
            "model_size_mb": self.model_size_mb,
            "top_k": predictions,
        }

    def _predict_tensor(self, tensor: np.ndarray) -> np.ndarray:
        """Runs a forward pass using either Keras or TFLite backend."""
        if self.is_tflite and self.interpreter is not None:
            in_dtype = self._tflite_input["dtype"]
            if tensor.shape[0] == 1:
                self.interpreter.set_tensor(self._tflite_input["index"], tensor.astype(in_dtype))
                self.interpreter.invoke()
                return np.asarray(self.interpreter.get_tensor(self._tflite_output["index"]), dtype=np.float32)
            rows = []
            for i in range(tensor.shape[0]):
                self.interpreter.set_tensor(self._tflite_input["index"], tensor[i : i + 1].astype(in_dtype))
                self.interpreter.invoke()
                rows.append(np.asarray(self.interpreter.get_tensor(self._tflite_output["index"])[0], dtype=np.float32))
            return np.vstack(rows)
        return self.model.predict(tensor, verbose=0)

    def predict(
        self,
        image_input: Union[str, Path, Image.Image],
        top_k: int = 5
    ) -> Dict[str, Any]:
        """Runs inference and returns predicted class, confidence, latency, and model size."""
        tensor = self.preprocess_image(image_input)

        start_time = time.perf_counter()
        probabilities = self._predict_tensor(tensor)[0]
        inference_time_ms = (time.perf_counter() - start_time) * 1000.0
        return self._format_prediction(probabilities, inference_time_ms, top_k=top_k)

    def predict_batch(
        self,
        image_inputs: List[Union[str, Path, Image.Image]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Runs batched inference on multiple leaf images and reports per-image latency."""
        if not image_inputs:
            return []

        tensors = np.concatenate(
            [self.preprocess_image(img) for img in image_inputs],
            axis=0,
        )
        start_time = time.perf_counter()
        probs_batch = self._predict_tensor(tensors)
        per_image_ms = ((time.perf_counter() - start_time) * 1000.0) / len(image_inputs)
        return [
            self._format_prediction(probs, per_image_ms, top_k=top_k)
            for probs in probs_batch
        ]


def predict(
    image_input: Union[str, Path, Image.Image],
    model_path: Union[str, Path] = "models/plant_disease_model.keras",
    class_names_path: Union[str, Path] = "models/class_names.json",
    top_k: int = 5
) -> Dict[str, Any]:
    """Single-call convenience function matching predict.py entry-point requirements."""
    predictor = PlantDiseasePredictor(model_path=model_path, class_names_path=class_names_path)
    return predictor.predict(image_input, top_k=top_k)


def main() -> None:
    """CLI entry point for single-image leaf disease inference."""
    parser = argparse.ArgumentParser(description="PlantVillage Inference Script")
    parser.add_argument("--image", type=str, required=True, help="Path to leaf image")
    parser.add_argument("--model", type=str, default="models/plant_disease_model.keras", help="Path to saved model")
    parser.add_argument("--class-names", type=str, default="models/class_names.json", help="Path to class names JSON")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions to display")
    args = parser.parse_args()

    results = predict(
        image_input=args.image,
        model_path=args.model,
        class_names_path=args.class_names,
        top_k=args.top_k,
    )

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
