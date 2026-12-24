"""
tests/test_models_and_pipeline.py
Owners: Khaled Mohamed Ahmed (24100541 — Baselines),
        Nouran Reda Moustafa (24100658 — Model A/B/C, hand param counts, GradientTape),
        Mohamed Yasser Mohamed (24100631 — Error analysis & inference round-trip)
"""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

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
        from src.utils.baselines import run_baselines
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
                self.assertTrue((sub / "failure_analysis_top20.csv").is_file(), f"Missing top20 CSV for {slug}")
                self.assertTrue((sub / "confusion_pairs.csv").is_file(), f"Missing pairs CSV for {slug}")
                self.assertTrue((sub / "error_analysis_samples.png").is_file(), f"Missing grid for {slug}")
                self.assertTrue((sub / "test_metrics.json").is_file(), f"Missing metrics JSON for {slug}")
                metrics_payload = json.loads((sub / "test_metrics.json").read_text(encoding="utf-8"))
                self.assertGreater(metrics_payload["test_samples"], 0)
                import pandas as pd
                mis_df = pd.read_csv(sub / "misclassified_images.csv")
                self.assertIn("failure_reason", mis_df.columns)

            from src.evaluate import discover_saved_models, export_demo_samples
            (tmp_path / "plant_disease_model.keras").write_bytes(b"final")
            (tmp_path / "model_c_seed42.keras").write_bytes(b"seed")
            discovered = discover_saved_models(tmp_path)
            self.assertIn("plant_disease_model", discovered)
            self.assertNotIn("model_c_seed42", discovered)

            samples_dir = tmp_path / "app_samples"
            exported = export_demo_samples(
                test_csv=proc_dir / "test.csv",
                eval_dir=eval_dir / "majority_baseline_trivial",
                samples_dir=samples_dir,
                num_samples=2,
                num_failures=2,
            )
            self.assertEqual(exported["samples"], 2)
            self.assertGreaterEqual(exported["failures"], 1)


@unittest.skipUnless(HAS_PANDAS and HAS_SKLEARN, "pandas and scikit-learn required")
class TestBonusOptimizationAndGeneralization(unittest.TestCase):
    """Tests TFLite benchmark tabulation/plotting and PlantDoc external dataset mapping."""

    def test_optimization_table_and_chart_generation(self):
        from src.utils.optimize import build_optimization_table, plot_optimization_comparison

        records = [
            {
                "variant": "Keras FP32",
                "artifact_path": "models/plant_disease_model.keras",
                "model_size_mb": 100.0,
                "avg_inference_ms": 40.0,
                "accuracy": 0.98,
                "macro_f1": 0.97,
                "macro_recall": 0.97,
                "agreement_with_keras_pct": 100.0,
                "samples_evaluated": 50,
            },
            {
                "variant": "TFLite Dynamic INT8",
                "artifact_path": "models/optimized/plant_disease_model_dynamic_int8.tflite",
                "model_size_mb": 25.0,
                "avg_inference_ms": 10.0,
                "accuracy": 0.975,
                "macro_f1": 0.965,
                "macro_recall": 0.964,
                "agreement_with_keras_pct": 99.0,
                "samples_evaluated": 50,
            },
        ]
        bench_df = build_optimization_table(records)
        self.assertAlmostEqual(float(bench_df.iloc[1]["size_reduction_pct"]), 75.0)
        self.assertAlmostEqual(float(bench_df.iloc[1]["speedup_vs_keras"]), 4.0)
        self.assertAlmostEqual(float(bench_df.iloc[1]["throughput_img_sec"]), 100.0)

        with tempfile.TemporaryDirectory() as tmp:
            chart_path = Path(tmp) / "opt.png"
            plot_optimization_comparison(bench_df, output_path=chart_path)
            self.assertTrue(chart_path.is_file())
            self.assertGreater(chart_path.stat().st_size, 1000)

    def test_external_plantdoc_label_mapping_and_scan(self):
        from PIL import Image
        from data.download_data import PLANT_VILLAGE_CLASSES
        from src.evaluate import map_external_label_to_plantvillage, scan_external_dataset

        self.assertEqual(
            map_external_label_to_plantvillage("Apple Scab Leaf", PLANT_VILLAGE_CLASSES),
            "Apple___Apple_scab",
        )
        self.assertEqual(
            map_external_label_to_plantvillage("Tomato leaf late blight", PLANT_VILLAGE_CLASSES),
            "Tomato___Late_blight",
        )
        self.assertIsNone(map_external_label_to_plantvillage("Unknown Weed Species", PLANT_VILLAGE_CLASSES))

        with tempfile.TemporaryDirectory() as tmp:
            ext_root = Path(tmp) / "plantdoc" / "test"
            for folder in ("Apple Scab Leaf", "Tomato leaf", "Unmapped_Class"):
                (ext_root / folder).mkdir(parents=True)
                Image.fromarray(np.full((24, 24, 3), 110, dtype=np.uint8)).save(ext_root / folder / "sample.jpg")

            ext_df = scan_external_dataset(Path(tmp) / "plantdoc", PLANT_VILLAGE_CLASSES)
            self.assertEqual(len(ext_df), 2)
            self.assertEqual(set(ext_df["label"]), {"Apple___Apple_scab", "Tomato___healthy"})

    def test_tflite_quantization_helpers(self):
        from src.predict import PlantDiseasePredictor
        from src.utils.optimize import _decode_tflite_tensor, _prepare_tflite_tensor

        float_tensor = np.array([[[[0.0, 0.5, 1.0]]]], dtype=np.float32)
        int8_details = {"dtype": np.int8, "quantization": (1.0 / 127.0, -128)}
        q = _prepare_tflite_tensor(float_tensor, int8_details)
        self.assertEqual(q.dtype, np.int8)
        deq = _decode_tflite_tensor(q, int8_details)
        self.assertEqual(deq.dtype, np.float32)
        np.testing.assert_allclose(deq, float_tensor, atol=0.02)

        q2 = PlantDiseasePredictor._prepare_tflite_input(float_tensor, int8_details)
        np.testing.assert_array_equal(q, q2)
        deq2 = PlantDiseasePredictor._decode_tflite_output(q2, int8_details)
        np.testing.assert_allclose(deq2, float_tensor, atol=0.02)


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

    def test_tflite_export_benchmark_and_predict_round_trip(self):
        import json
        from PIL import Image
        from src.data import save_processed_splits, scan_and_catalog_dataset, split_dataset
        from src.models import build_custom_cnn
        from src.utils.optimize import run_optimization_benchmark
        from src.predict import PlantDiseasePredictor

        classes = ["Apple___Apple_scab", "Apple___healthy", "Tomato___healthy"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            proc_dir = tmp_path / "processed"
            for cls_name in classes:
                (raw_dir / cls_name).mkdir(parents=True)
                for i in range(6):
                    Image.fromarray(np.full((32, 32, 3), 100 + i * 5, dtype=np.uint8)).save(raw_dir / cls_name / f"{i}.png")

            df = scan_and_catalog_dataset(raw_dir)
            tr, va, te = split_dataset(df, random_state=42)
            save_processed_splits(tr, va, te, out_dir=proc_dir)

            model = build_custom_cnn(input_shape=(32, 32, 3), num_classes=3, filters=(8,), dense_units=16)
            model.compile(optimizer="adam", loss="categorical_crossentropy")
            model_file = tmp_path / "tiny.keras"
            names_file = tmp_path / "class_names.json"
            model.save(str(model_file))
            names_file.write_text(json.dumps(classes), encoding="utf-8")

            bench_csv = tmp_path / "opt_bench.csv"
            bench_png = tmp_path / "opt_chart.png"
            bench_df = run_optimization_benchmark(
                model_path=model_file,
                test_csv=proc_dir / "test.csv",
                class_names_path=names_file,
                output_dir=tmp_path / "optimized",
                benchmark_csv=bench_csv,
                plot_path=bench_png,
                train_csv=proc_dir / "train.csv",
                max_samples=3,
            )
            self.assertGreaterEqual(len(bench_df), 4)
            self.assertTrue(bench_csv.is_file())
            self.assertTrue(bench_png.is_file())

            fp16_path = tmp_path / "optimized" / "tiny_fp16.tflite"
            self.assertTrue(fp16_path.is_file())
            tflite_pred = PlantDiseasePredictor(fp16_path, names_file)
            res = tflite_pred.predict(raw_dir / "Apple___healthy" / "0.png", top_k=2)
            self.assertEqual(len(res["top_k"]), 2)
            self.assertIn(res["predicted_class"], classes)

    def test_external_dataset_evaluation_end_to_end(self):
        import json
        from PIL import Image
        from src.evaluate import evaluate_external_dataset
        from src.models import build_custom_cnn

        classes = ["Apple___Apple_scab", "Tomato___healthy"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ext_test = tmp_path / "plantdoc" / "test"
            for folder in ("Apple Scab Leaf", "Tomato leaf"):
                (ext_test / folder).mkdir(parents=True)
                for i in range(4):
                    Image.fromarray(np.full((32, 32, 3), 80 + i * 20, dtype=np.uint8)).save(ext_test / folder / f"{i}.jpg")

            model = build_custom_cnn(input_shape=(32, 32, 3), num_classes=2, filters=(8,), dense_units=16)
            model_file = tmp_path / "ext.keras"
            names_file = tmp_path / "class_names.json"
            model.save(str(model_file))
            names_file.write_text(json.dumps(classes), encoding="utf-8")

            ext_out = tmp_path / "ext_eval"
            payload = evaluate_external_dataset(
                model_path=model_file,
                external_dir=tmp_path / "plantdoc",
                class_names_path=names_file,
                output_dir=ext_out,
                reference_test_metrics_path=None,
                batch_size=4,
            )
            self.assertEqual(payload["external_samples"], 8)
            self.assertIn("mapped_macro_f1", payload)
            self.assertTrue((ext_out / "domain_shift_summary.csv").is_file())
            self.assertTrue((ext_out / "confusion_matrix.png").is_file())

    def test_train_single_run_and_multiseed_end_to_end(self):
        from PIL import Image
        from src.train import run_multi_seed_training

        classes = ["Apple___Apple_scab", "Apple___healthy", "Tomato___healthy"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            rng = np.random.default_rng(7)
            for cls_name in classes:
                (raw_dir / cls_name).mkdir(parents=True)
                for i in range(6):
                    Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(raw_dir / cls_name / f"{i}.png")

            final_model = tmp_path / "models" / "final_model.keras"
            cfg = {
                "experiment_name": "unit_test_cnn",
                "random_seed": 42,
                "seeds": [42, 43],
                "data": {
                    "raw_dir": str(raw_dir),
                    "processed_dir": str(tmp_path / "processed"),
                    "image_size": [32, 32],
                    "num_channels": 3,
                    "num_classes": 3,
                    "splits": {"train": 0.70, "val": 0.15, "test": 0.15},
                    "deduplication": {"enable": True},
                    "use_class_weights": True,
                    "augmentation": {"enable": True},
                },
                "model": {
                    "architecture": "custom_cnn",
                    "filters": [4, 8],
                    "kernel_size": 3,
                    "dropout_rate": 0.2,
                    "dense_units": 8,
                },
                "training": {
                    "batch_size": 4,
                    "epochs": 1,
                    "optimizer": "adam",
                    "learning_rate": 0.001,
                    "loss": "categorical_crossentropy",
                    "use_gradient_tape": True,
                    "early_stopping": {"enable": True, "patience": 2, "monitor": "val_loss"},
                    "reduce_lr": {"enable": False},
                },
                "output": {
                    "checkpoints_dir": str(tmp_path / "models" / "checkpoints"),
                    "final_model_path": str(final_model),
                    "class_names_path": str(tmp_path / "models" / "class_names.json"),
                    "experiments_log_path": str(tmp_path / "experiments" / "experiment_log.csv"),
                    "curves_dir": str(tmp_path / "experiments" / "curves"),
                    "eval_dir": str(tmp_path / "experiments" / "evaluation"),
                },
            }
            summary = run_multi_seed_training(cfg, author="Test Runner", final_model_path=final_model)
            self.assertTrue(final_model.is_file())
            self.assertEqual(len(summary["runs"]), 2)
            self.assertIn("val_macro_f1_mean", summary)
            # Intermediate seeds stay in checkpoints/seeds/, never cluttering models/
            self.assertFalse((final_model.parent / "unit_test_cnn_seed42.keras").exists())
            self.assertTrue((tmp_path / "models" / "checkpoints" / "seeds" / "unit_test_cnn_seed42.keras").is_file())



@unittest.skipUnless(HAS_TF, "TensorFlow required")
class TestTuningModelAndTFLite(unittest.TestCase):
    """Checks the tuning CNN size and that TFLite export keeps the model's predictions."""

    def test_tuning_config_builds_the_logged_model(self):
        from src.train import build_model_from_config
        from src.utils.config import PROJECT_ROOT, load_experiment_config

        cfg = load_experiment_config(PROJECT_ROOT / "configs" / "tuning_lr_0.001.yaml")
        model = build_model_from_config(cfg, tuple(cfg["data"]["image_size"]), 38)
        self.assertEqual(model.count_params(), 114662)

    def test_tflite_fp32_matches_keras_with_batchnorm(self):
        import tensorflow as tf
        from src.models import build_custom_cnn
        from src.utils.optimize import _convert_single_tflite

        rng = np.random.default_rng(0)
        images = rng.random((8, 32, 32, 3), dtype=np.float32)
        targets = np.eye(4, dtype=np.float32)[rng.integers(0, 4, 8)]
        model = build_custom_cnn((32, 32, 3), 4, dense_units=8, filters=(4, 8))
        model.compile("adam", "categorical_crossentropy")
        model.fit(images, targets, epochs=3, verbose=0)

        with tempfile.TemporaryDirectory() as tmp:
            path = _convert_single_tflite(model, Path(tmp) / "model.tflite")
            interpreter = tf.lite.Interpreter(model_content=path.read_bytes())
        interpreter.allocate_tensors()
        interpreter.set_tensor(interpreter.get_input_details()[0]["index"], images[:1])
        interpreter.invoke()
        lite = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])
        np.testing.assert_allclose(lite, model.predict(images[:1], verbose=0), atol=1e-5)


if __name__ == "__main__":
    unittest.main()
