"""
tests/test_models_and_pipeline.py
Owners: Khaled Mohamed Ahmed (24100541 — Baselines),
        Nouran Reda Moustafa (24100658 — Model A/B/C, hand param counts, GradientTape),
        Mohamed Yasser Mohamed (24100631 — Error analysis & inference round-trip)
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
try:
    import tensorflow as _tf_probe  # noqa: F401
    HAS_TF = True
except Exception:
    HAS_TF = False


@unittest.skipUnless(HAS_PANDAS and HAS_SKLEARN, "pandas and scikit-learn required")
class TestBaselinesAndErrorCategories(unittest.TestCase):
    """Tests trivial majority baseline, logistic baseline, and error categorization."""

    def test_majority_class_baseline(self):
        from src.models import MajorityClassBaseline

        y_train = np.array([0, 1, 1, 1, 2])
        clf = MajorityClassBaseline(num_classes=3).fit(y_train)
        preds = clf.predict(np.zeros((4, 10)))
        np.testing.assert_array_equal(preds, np.array([1, 1, 1, 1]))
        probs = clf.predict_proba(np.zeros((2, 10)))
        self.assertEqual(probs.shape, (2, 3))
        self.assertAlmostEqual(float(probs[0, 1]), 1.0)

    def test_failure_categorization(self):
        from src.evaluate import classify_failure_category

        self.assertEqual(
            classify_failure_category("Tomato___Late_blight", "Tomato___healthy"),
            "Healthy vs Diseased (False Negative)",
        )
        self.assertEqual(
            classify_failure_category("Tomato___healthy", "Tomato___Late_blight"),
            "Healthy vs Diseased (False Positive)",
        )
        self.assertEqual(
            classify_failure_category("Tomato___Early_blight", "Tomato___Late_blight"),
            "Same-Crop Disease Confusion",
        )
        self.assertEqual(
            classify_failure_category("Apple___Black_rot", "Grape___Black_rot"),
            "Cross-Crop Visual Confusion",
        )


@unittest.skipUnless(HAS_TF and HAS_SKLEARN and HAS_PANDAS, "TensorFlow stack required")
class TestKerasModelsAndGradientTape(unittest.TestCase):
    """Tests Model A/B/C construction, hand param counts, GradientTape, and predict round-trip."""

    def test_model_a_hand_parameter_counts_exact(self):
        from src.models import build_custom_cnn, compute_hand_parameter_counts

        model_a = build_custom_cnn(input_shape=(224, 224, 3), num_classes=38)
        info = compute_hand_parameter_counts(model_a)
        self.assertTrue(info["all_layers_match"])
        self.assertEqual(info["total_params"], 540934)
        self.assertEqual(info["trainable_params"], 539974)
        self.assertEqual(info["non_trainable_params"], 960)

    def test_gradient_tape_reduces_loss(self):
        import tensorflow as tf
        from src.models import build_custom_cnn, demonstrate_gradient_tape_training

        tf.keras.utils.set_random_seed(42)
        model = build_custom_cnn(input_shape=(64, 64, 3), num_classes=4, filters=(8, 16), dense_units=16)
        x = np.random.rand(4, 64, 64, 3).astype("float32")
        y = tf.keras.utils.to_categorical([0, 1, 2, 3], 4)

        res = demonstrate_gradient_tape_training(
            model,
            x,
            y,
            optimizer=tf.keras.optimizers.Adam(1e-2),
            num_steps=5,
            restore_weights=True,
        )
        self.assertTrue(res["loss_decreased"], f"Expected loss to drop, got {res['losses']}")

    def test_save_load_and_predict_round_trip(self):
        import json
        from PIL import Image
        from src.models import build_custom_cnn
        from src.predict import PlantDiseasePredictor

        model = build_custom_cnn(input_shape=(64, 64, 3), num_classes=3, filters=(8,), dense_units=16)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_file = tmp_path / "test_model.keras"
            names_file = tmp_path / "class_names.json"
            img_file = tmp_path / "leaf.png"

            model.save(str(model_file))
            names_file.write_text(json.dumps(["Apple___Black_rot", "Apple___healthy", "Tomato___healthy"]))
            Image.fromarray(np.full((80, 80, 3), 128, dtype=np.uint8)).save(img_file)

            predictor = PlantDiseasePredictor(model_file, names_file)
            out = predictor.predict(img_file, top_k=3)
            self.assertIn(out["predicted_class"], ["Apple___Black_rot", "Apple___healthy", "Tomato___healthy"])
            self.assertEqual(len(out["top_k"]), 3)
            self.assertGreater(out["model_size_mb"], 0.0)


if __name__ == "__main__":
    unittest.main()
