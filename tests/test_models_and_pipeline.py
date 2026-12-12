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

    def test_baselines_and_per_model_evaluation_end_to_end(self):
        import json
        from PIL import Image
        from src.baselines import run_baselines
        from src.data import save_processed_splits, scan_and_catalog_dataset, split_dataset
        from src.evaluate import evaluate_test_set
        from src.train import _build_arg_parser

        args = _build_arg_parser().parse_args(["--reproduce"])
        self.assertTrue(args.reproduce)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            proc_dir = tmp_path / "processed"
            eval_dir = tmp_path / "evaluation"
            rng = np.random.default_rng(99)

            classes = ["Apple___Apple_scab", "Apple___healthy", "Tomato___Late_blight"]
            for cls_idx, cls_name in enumerate(classes):
                cls_dir = raw_dir / cls_name
                cls_dir.mkdir(parents=True)
                for i in range(14):
                    arr = np.full((32, 32, 3), 40 + cls_idx * 70, dtype=np.uint8)
                    arr = np.clip(arr.astype(np.int16) + rng.integers(-15, 16, (32, 32, 3)), 0, 255).astype(np.uint8)
                    Image.fromarray(arr).save(cls_dir / f"leaf_{i}.png")

            df = scan_and_catalog_dataset(raw_dir)
            train_df, val_df, test_df = split_dataset(df, random_state=42)
            save_processed_splits(train_df, val_df, test_df, out_dir=proc_dir)

            names_file = tmp_path / "class_names.json"
            names_file.write_text(json.dumps(classes), encoding="utf-8")

            baseline_csv = tmp_path / "baseline_comparison.csv"
            baseline_plot = tmp_path / "baseline_comparison.png"
            base_df = run_baselines(
                train_csv=proc_dir / "train.csv",
                eval_csv=proc_dir / "val.csv",
                output_csv=baseline_csv,
                pixel_size=16,
                max_iter=50,
                plot_path=baseline_plot,
            )
            self.assertEqual(len(base_df), 2)
            self.assertIn("parameters", base_df.columns)
            self.assertTrue(baseline_csv.is_file())
            self.assertTrue(baseline_plot.is_file())

            eval_test_df = test_df.copy()
            # Ensure >= 12 samples for grid test and verify all per-model artifacts
            res = evaluate_test_set(
                model_path=None,
                test_csv=str(proc_dir / "test.csv"),
                train_csv=str(proc_dir / "train.csv"),
                class_names_path=str(names_file),
                output_dir=str(eval_dir),
                baselines_only=True,
            )
            self.assertIn("macro_f1", res)
            self.assertTrue((eval_dir / "test_model_comparison.csv").is_file())
            for slug in ("majority_baseline_trivial", "logistic_regression_32x32_pixels"):
                sub = eval_dir / slug
                self.assertTrue((sub / "confusion_matrix.png").is_file(), f"Missing CM for {slug}")
                self.assertTrue((sub / "roc_curves.png").is_file(), f"Missing ROC for {slug}")
                self.assertTrue((sub / "misclassified_images.csv").is_file(), f"Missing CSV for {slug}")
                self.assertTrue((sub / "confusion_pairs.csv").is_file(), f"Missing pairs CSV for {slug}")
                self.assertTrue((sub / "error_analysis_samples.png").is_file(), f"Missing grid for {slug}")
                self.assertTrue((sub / "test_metrics.json").is_file(), f"Missing metrics JSON for {slug}")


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

            batch_out = predictor.predict_batch([img_file, img_file], top_k=2)
            self.assertEqual(len(batch_out), 2)
            self.assertEqual(len(batch_out[0]["top_k"]), 2)

    def test_keras_generators_and_evaluate_test_set(self):
        import json
        from PIL import Image
        from src.data import get_data_generators, save_processed_splits, scan_and_catalog_dataset, split_dataset
        from src.evaluate import evaluate_test_set
        from src.models import build_custom_cnn

        classes = ["Apple___Black_rot", "Apple___healthy", "Tomato___healthy"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            proc_dir = tmp_path / "processed"
            eval_dir = tmp_path / "evaluation"
            rng = np.random.default_rng(11)
            for cls_name in classes:
                cls_dir = raw_dir / cls_name
                cls_dir.mkdir(parents=True)
                for i in range(10):
                    Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(cls_dir / f"img_{i}.png")

            df = scan_and_catalog_dataset(raw_dir)
            train_df, val_df, test_df = split_dataset(df, random_state=42)
            save_processed_splits(train_df, val_df, test_df, out_dir=proc_dir)

            train_gen, val_gen, test_gen = get_data_generators(
                train_df, val_df, test_df, target_size=(64, 64), batch_size=4, augment=True, seed=42
            )
            model = build_custom_cnn(input_shape=(64, 64, 3), num_classes=3, filters=(8,), dense_units=16)
            model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
            model.fit(train_gen, validation_data=val_gen, epochs=1, verbose=0)

            model_file = tmp_path / "cnn.keras"
            names_file = tmp_path / "class_names.json"
            model.save(str(model_file))
            names_file.write_text(json.dumps(classes), encoding="utf-8")

            res = evaluate_test_set(
                model_path=str(model_file),
                test_csv=str(proc_dir / "test.csv"),
                train_csv=str(proc_dir / "train.csv"),
                class_names_path=str(names_file),
                output_dir=str(eval_dir),
                batch_size=4,
                include_baselines=True,
                include_all_models=True,
                models_dir=str(tmp_path),
            )
            self.assertIn("macro_f1", res)
            self.assertTrue((eval_dir / "confusion_matrix.png").is_file())
            self.assertTrue((eval_dir / "roc_curves.png").is_file())
            self.assertTrue((eval_dir / "confusion_pairs.csv").is_file())
            self.assertTrue((eval_dir / "test_model_comparison.csv").is_file())


if __name__ == "__main__":
    unittest.main()
