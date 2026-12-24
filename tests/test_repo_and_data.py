"""
tests/test_repo_and_data.py
Owners: Omar Hany Adel (24100597 — Tech Lead, repo & config integrity)
        & Adham Mohamed Waheed (24100500 — Data Engineer, download, dedup & leakage tests)
"""

import ast
import csv
import importlib.util
import json
import py_compile
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from data.download_data import (
    PLANT_VILLAGE_CLASSES,
    _flatten_nested_plantvillage_dir,
    verify_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HAS_PANDAS = importlib.util.find_spec("pandas") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


def all_notebooks():
    """Returns the presentation notebooks and the per-member experiment notebooks."""
    return sorted((REPO_ROOT / "notebooks").glob("*.ipynb")) + sorted(
        (REPO_ROOT / "experiments" / "notebooks").glob("*.ipynb")
    )


def write_class_folders(root, classes=PLANT_VILLAGE_CLASSES):
    """Writes one tiny image per class folder: a throw-away fixture for unit tests only."""
    for i, name in enumerate(classes):
        (root / name).mkdir(parents=True)
        Image.fromarray(np.full((8, 8, 3), i, dtype=np.uint8)).save(root / name / "leaf.png")


class TestRepositoryIntegrity(unittest.TestCase):
    """Validates repository files, configs, notebooks, and Python syntax."""

    def test_required_files_exist(self):
        required = [
            "README.md",
            "requirements.txt",
            "requirements-demo.txt",
            "pytest.ini",
            ".streamlit/config.toml",
            "src/__init__.py",
            "src/utils/config.py",
            "src/data.py",
            "src/utils/baselines.py",
            "src/models.py",
            "src/train.py",
            "src/utils/experiments.py",
            "configs/ablation_units_256.yaml",
            "configs/ablation_units_1024.yaml",
            "src/evaluate.py",
            "src/utils/optimize.py",
            "src/predict.py",
            "data/download_data.py",
            "app/app.py",
            "experiments/experiment_log.csv",
            "experiments/baseline_comparison.csv",
            "experiments/baseline_test_comparison.csv",
            "experiments/curves/learning_rate_accuracy.png",
            "experiments/curves/learning_rate_loss.png",
            "experiments/curves/batch_size_accuracy.png",
            "experiments/curves/batch_size_loss.png",
            "experiments/curves/optimizer_accuracy.png",
            "experiments/curves/optimizer_loss.png",
            "experiments/evaluation/test_model_comparison.csv",
            "experiments/evaluation/vgg16_frozen/test_metrics.json",
            "experiments/evaluation/vgg16_frozen/confusion_matrix.png",
            "experiments/evaluation/vgg16_frozen/error_analysis_samples.png",
            "experiments/evaluation/vgg16_frozen/classification_report.csv",
            "experiments/evaluation/vgg16_frozen/misclassified_images.csv",
            "experiments/evaluation/vgg16_frozen/confusion_pairs.csv",
            "experiments/vgg16_study/ablation_studies.csv",
            "experiments/vgg16_study/final_three_seeds.csv",
            "experiments/vgg16_study/final_metrics_summary.csv",
            "models/class_names.json",
            "models/preprocessing_config.json",
            "notebooks/01_eda.ipynb",
            "notebooks/02_results.ipynb",
            "experiments/notebooks/03_model_architect_experiments.ipynb",
            "experiments/notebooks/04_hyperparameter_tuning.ipynb",
            "experiments/notebooks/05_baselines_and_model_a.ipynb",
            "experiments/notebooks/06_colab_full_pipeline.ipynb",
            "report/README.md",
            "report/param_count.md",
            "report/AIE231_PlantVillage_Report.pdf",
            "report/AIE231_PlantVillage_Slides.pdf",
        ]
        for rel in required:
            self.assertTrue((REPO_ROOT / rel).exists(), f"Missing required file: {rel}")

    def test_layout_matches_course_specification(self):
        """AIE231 spec 6.1: five core files in src/, and only the EDA and results notebooks."""
        core = {p.name for p in (REPO_ROOT / "src").glob("*.py")} - {"__init__.py"}
        self.assertEqual(core, {"data.py", "models.py", "train.py", "evaluate.py", "predict.py"})
        notebooks = {p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")}
        self.assertEqual(notebooks, {"01_eda.ipynb", "02_results.ipynb"})
        for folder in ("configs", "data", "experiments", "models", "app", "report"):
            self.assertTrue((REPO_ROOT / folder).is_dir(), f"Missing folder: {folder}")

    def test_tuning_configs_match_the_logged_runs(self):
        """Each LR / batch-size / optimizer run in the log has one config with the same settings."""
        from src.utils.config import load_experiment_config
        from src.utils.experiments import CONFIG_STUDIES

        with open(REPO_ROOT / "experiments" / "experiment_log.csv", encoding="utf-8") as handle:
            logged = {row["run_id"]: row for row in csv.DictReader(handle)}
        for study in ("lr", "bs", "optimizer"):
            for run in CONFIG_STUDIES[study].runs:
                cfg = load_experiment_config(REPO_ROOT / "configs" / f"{run.config}.yaml")
                row = logged[run.run_id]
                self.assertEqual(float(cfg["training"]["learning_rate"]), float(row["learning_rate"]), run)
                self.assertEqual(cfg["training"]["batch_size"], int(row["batch_size"]), run)
                self.assertEqual(cfg["training"]["optimizer"], row["optimizer"].lower(), run)
                self.assertEqual(cfg["training"]["epochs"], int(row["epochs"]), run)
                self.assertEqual(cfg["model"]["dense_units"], int(row["dense_units"]), run)
                self.assertEqual(cfg["model"]["dropout_rate"], float(row["dropout_rate"]), run)
                self.assertEqual(str(cfg["data"]["augmentation"]["enable"]), row["augmentation"], run)
                self.assertEqual(str(cfg["data"]["use_class_weights"]), row["class_weights"], run)

    def test_only_model_c_writes_the_final_model(self):
        """Tuning and ablation runs must not overwrite models/plant_disease_model.keras."""
        from src.utils.config import load_experiment_config

        final = "models/plant_disease_model.keras"
        writers = {
            path.stem
            for path in (REPO_ROOT / "configs").glob("*.yaml")
            if load_experiment_config(path)["output"]["final_model_path"] == final
        }
        self.assertEqual(writers, {"default_config", "model_c_finetune"})

    def test_requirements_pinned_exact_versions(self):
        for req_name in ("requirements.txt", "requirements-demo.txt", "app/requirements.txt"):
            req_path = REPO_ROOT / req_name
            self.assertTrue(req_path.exists(), f"Missing requirements file: {req_name}")
            lines = [
                raw.split("#", 1)[0].strip()
                for raw in req_path.read_text(encoding="utf-8").splitlines()
                if raw.split("#", 1)[0].strip()
            ]
            self.assertGreaterEqual(len(lines), 8, f"Unexpectedly few deps in {req_name}")
            for line in lines:
                self.assertIn("==", line, f"Dependency in {req_name} is not pinned with '==': {line}")

    def test_preprocessing_config_valid(self):
        cfg = json.loads((REPO_ROOT / "models" / "preprocessing_config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["image_size"], [224, 224])
        self.assertEqual(cfg["num_classes"], 38)
        self.assertAlmostEqual(sum(cfg["split_ratios"].values()), 1.0, places=5)

    def test_notebooks_import_from_src(self):
        for nb_path in all_notebooks():
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            all_code = "\n".join(
                "".join(c.get("source", []))
                for c in nb["cells"]
                if c.get("cell_type") == "code"
            )
            self.assertRegex(
                all_code,
                r"(from\s+src\.|import\s+src\.)",
                f"Notebook {nb_path.name} must import modular code from src/",
            )

    def test_public_symbols_have_docstrings(self):
        targets = sorted((REPO_ROOT / "src").rglob("*.py")) + [
            REPO_ROOT / "data" / "download_data.py",
            REPO_ROOT / "app" / "app.py",
        ]
        missing = []
        for py_path in targets:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            if ast.get_docstring(tree) is None:
                missing.append(f"{py_path.relative_to(REPO_ROOT)}::<module>")
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if node.name.startswith("_"):
                        continue
                    if ast.get_docstring(node) is None:
                        missing.append(f"{py_path.relative_to(REPO_ROOT)}::{node.name}")
                    if isinstance(node, ast.ClassDef):
                        for item in node.body:
                            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                                if ast.get_docstring(item) is None:
                                    missing.append(
                                        f"{py_path.relative_to(REPO_ROOT)}::{node.name}.{item.name}"
                                    )
        self.assertEqual(missing, [], f"Missing docstrings: {missing}")

    def test_no_duplicate_root_artifacts(self):
        removed = [
            "PlantVillage_Data_Colab.ipynb",
            "notebooks/data.ipynb",
            "notebooks/data.py",
            "Experiments_Notebook_Shahd",
            "MillStone3_Notebook_Shahd",
            "Shahd_Milestone4",
            "Shahd_Milestone4/Reference_Milestone3",
        ]
        for rel in removed:
            self.assertFalse((REPO_ROOT / rel).exists(), f"Duplicate/misplaced artifact still exists: {rel}")

    def test_python_files_compile(self):
        py_files = list((REPO_ROOT / "src").rglob("*.py")) + [
            REPO_ROOT / "data" / "download_data.py",
            REPO_ROOT / "app" / "app.py",
        ]
        for path in py_files:
            py_compile.compile(str(path), doraise=True)

    def test_yaml_configs_valid(self):
        config_files = sorted((REPO_ROOT / "configs").glob("*.yaml"))
        self.assertGreaterEqual(len(config_files), 7)
        for cfg_path in config_files:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            self.assertIsInstance(cfg, dict, f"Invalid YAML in {cfg_path}")
            self.assertIn("experiment_name", cfg)
            self.assertIn("model", cfg)
            self.assertIn("training", cfg)
            if "data" in cfg and "splits" in cfg["data"]:
                splits = cfg["data"]["splits"]
                self.assertAlmostEqual(
                    splits["train"] + splits["val"] + splits["test"], 1.0, places=5
                )

    def test_experiment_log_schema(self):
        expected_cols = [
            "run_id", "date", "author", "model", "learning_rate", "batch_size",
            "optimizer", "dense_units", "dropout_rate", "augmentation",
            "class_weights", "epochs", "random_seed", "training_time_sec",
            "parameters", "train_loss", "train_acc", "val_loss", "val_acc",
            "val_macro_f1", "notes",
        ]
        log_path = REPO_ROOT / "experiments" / "experiment_log.csv"
        with open(log_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, expected_cols)
            rows = list(reader)
        self.assertGreaterEqual(len(rows), 15)

    def test_class_names_and_notebooks_valid_json(self):
        with open(REPO_ROOT / "models" / "class_names.json", "r", encoding="utf-8") as f:
            classes = json.load(f)
        self.assertEqual(len(classes), 38)
        self.assertEqual(classes, PLANT_VILLAGE_CLASSES)

        for nb_path in all_notebooks():
            with open(nb_path, "r", encoding="utf-8") as f:
                nb = json.load(f)
            self.assertIn("cells", nb, f"Invalid notebook: {nb_path}")
            self.assertGreater(len(nb["cells"]), 3)

    @unittest.skipUnless(HAS_PANDAS, "pandas required")
    def test_app_discovers_failure_cases_from_evaluation_csv(self):
        import types
        import sys as _sys

        dummy_st = types.ModuleType("streamlit")
        dummy_st.set_page_config = lambda **kwargs: None
        dummy_st.markdown = lambda *args, **kwargs: None
        dummy_st.cache_resource = lambda fn: fn

        prev_st = _sys.modules.get("streamlit")
        prev_app = _sys.modules.pop("app.app", None)
        try:
            _sys.modules["streamlit"] = dummy_st
            import app.app as app_module

            with tempfile.TemporaryDirectory() as tmp:
                tmp_root = Path(tmp)
                img_path = tmp_root / "leaf_err.png"
                Image.fromarray(np.full((16, 16, 3), 90, dtype=np.uint8)).save(img_path)

                eval_dir = tmp_root / "experiments" / "evaluation" / "model_c"
                eval_dir.mkdir(parents=True)
                (tmp_root / "models" / "optimized").mkdir(parents=True)
                (tmp_root / "models" / "checkpoints").mkdir(parents=True)
                (tmp_root / "models" / "studies").mkdir(parents=True)
                (tmp_root / "models" / "model_c.keras").write_bytes(b"k")
                (tmp_root / "models" / "checkpoints" / "tmp_best.keras").write_bytes(b"c")
                (tmp_root / "models" / "studies" / "abl.keras").write_bytes(b"s")
                (tmp_root / "models" / "optimized" / "model_c_fp16.tflite").write_bytes(b"t")
                (eval_dir / "test_metrics.json").write_text(
                    json.dumps({"model": "Model C Test", "macro_f1": 0.95, "accuracy": 0.96, "macro_auc": 0.99, "micro_auc": None}),
                    encoding="utf-8",
                )
                with open(eval_dir / "misclassified_images.csv", "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=["filepath", "demo_filepath", "true_class", "predicted_class", "failure_category", "failure_reason"],
                    )
                    writer.writeheader()
                    writer.writerow({
                        "filepath": "missing/raw/path.png",
                        "demo_filepath": str(img_path),
                        "true_class": "Tomato___Early_blight",
                        "predicted_class": "Tomato___Late_blight",
                        "failure_category": "Same-crop disease confusion",
                        "failure_reason": "Overlapping lesions",
                    })

                orig_root = app_module.PROJECT_ROOT
                try:
                    app_module.PROJECT_ROOT = tmp_root
                    cases = app_module._discover_failure_cases()
                    discovered_models = app_module._discover_models()
                    discovered_evals = app_module._discover_evaluation_dirs()
                finally:
                    app_module.PROJECT_ROOT = orig_root

                self.assertEqual(len(cases), 1)
                self.assertEqual(cases[0]["model_tag"], "model_c")
                self.assertEqual(cases[0]["true_class"], "Tomato___Early_blight")
                self.assertEqual(cases[0]["predicted_class"], "Tomato___Late_blight")
                self.assertEqual(cases[0]["failure_reason"], "Overlapping lesions")
                self.assertEqual(sorted(p.suffix for p in discovered_models), [".keras", ".tflite"])
                self.assertEqual(list(discovered_evals.keys()), ["Model C Test"])
        finally:
            _sys.modules.pop("app.app", None)
            if prev_app is not None:
                _sys.modules["app.app"] = prev_app
            if prev_st is not None:
                _sys.modules["streamlit"] = prev_st
            else:
                _sys.modules.pop("streamlit", None)


class TestDataAcquisition(unittest.TestCase):
    """Tests installing the 38 class folders, flattening, and corruption detection."""

    def test_verify_dataset_detects_corrupt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "plantvillage"
            write_class_folders(dest)
            self.assertTrue(verify_dataset(dest))

            # Corrupt one file and ensure verify_dataset catches it
            bad_file = dest / PLANT_VILLAGE_CLASSES[0] / "corrupt.jpg"
            bad_file.write_bytes(b"not an image")
            self.assertFalse(verify_dataset(dest))

    def test_install_color_images_requires_all_38_classes(self):
        from data.download_data import _install_color_images

        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "color", Path(tmp) / "raw"
            write_class_folders(source, PLANT_VILLAGE_CLASSES[:15])
            with self.assertRaises(RuntimeError):
                _install_color_images(source, dest)
            write_class_folders(source, PLANT_VILLAGE_CLASSES[15:])
            self.assertEqual(_install_color_images(source, dest), 38)

    def test_missing_dataset_is_an_error_and_never_replaced_by_generated_images(self):
        from src.train import ensure_raw_data

        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            with self.assertRaises(FileNotFoundError):
                ensure_raw_data({"data": {"raw_dir": str(raw_dir)}})
            self.assertFalse(raw_dir.exists())

    def test_flatten_nested_plantvillage_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            nested_cls = dest / "PlantVillage" / "Tomato___healthy"
            nested_cls.mkdir(parents=True)
            Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(nested_cls / "img.png")

            _flatten_nested_plantvillage_dir(dest)
            self.assertTrue((dest / "Tomato___healthy" / "img.png").is_file())
            self.assertFalse((dest / "PlantVillage").exists())

    def test_extract_mendeley_zip_normalizes_classes_and_drops_background(self):
        from data.download_data import extract_local_zip

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dest = tmp_path / "raw_plantvillage"

            staging = tmp_path / "staging" / "Plant_leaf_diseases_dataset_with_augmentation"
            for folder in ("Tomato___healthy", "Cherry___healthy", "Background_without_leaves"):
                (staging / folder).mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((16, 16, 3), 128, dtype=np.uint8)).save(staging / folder / "leaf.jpg")

            zip_file = tmp_path / "Plant_leaf_diseases_dataset_with_augmentation.zip"
            with zipfile.ZipFile(zip_file, "w") as zf:
                for p in (tmp_path / "staging").rglob("*"):
                    if p.is_file():
                        zf.write(p, p.relative_to(tmp_path / "staging"))

            extract_local_zip(zip_file, dest)
            self.assertFalse((dest / "Plant_leaf_diseases_dataset_with_augmentation").exists())
            self.assertFalse((dest / "Background_without_leaves").exists())
            self.assertFalse((dest / "Cherry___healthy").exists())
            self.assertTrue((dest / "Cherry_(including_sour)___healthy" / "leaf.jpg").is_file())
            self.assertTrue((dest / "Tomato___healthy" / "leaf.jpg").is_file())
            self.assertTrue(verify_dataset(dest))


@unittest.skipUnless(HAS_PANDAS and HAS_SKLEARN, "pandas and scikit-learn required")
class TestDataPipelineAndLeakage(unittest.TestCase):
    """Tests src.data scanning, hash-grouped splitting, leakage checks, and preprocessing."""

    def test_photos_of_one_leaf_form_one_split_group(self):
        """Same leaf id or same hash joins images, and the links chain."""
        from src.data import assign_split_groups, leaf_id_for_image

        leaf_map = {"rs_hl 0001": ["Tomato___healthy:::7.0", "Potato___healthy:::3.0"]}
        self.assertEqual(
            leaf_id_for_image("x/uuid___RS_HL 0001.JPG", "Potato___healthy", leaf_map), "Potato___healthy:::3.0"
        )
        self.assertEqual(leaf_id_for_image("x/uuid___other.JPG", "Potato___healthy", leaf_map), "")
        groups = assign_split_groups(["a", "b", "b", "c", "d"], ["L1", "L1", "L2", "L2", ""])
        self.assertEqual(len(set(groups[:4])), 1)
        self.assertNotEqual(groups[4], groups[0])

    def test_near_duplicate_hash_is_orientation_invariant(self):
        """Rotated, flipped, resized and re-compressed copies share one hash; other images do not."""
        from src.data import compute_image_hash

        rng = np.random.default_rng(0)
        base = np.kron(rng.integers(0, 256, (16, 16, 3)), np.ones((16, 16, 1))).astype("uint8")
        other = np.kron(rng.integers(0, 256, (16, 16, 3)), np.ones((16, 16, 1))).astype("uint8")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            leaf = Image.fromarray(base)
            copies = {"original.png": leaf, "resized.png": leaf.resize((200, 200)),
                      "other.png": Image.fromarray(other)}
            for k in range(4):
                copies[f"rot{k}.png"] = Image.fromarray(np.rot90(base, k).copy())
                copies[f"flip_rot{k}.png"] = Image.fromarray(np.rot90(np.fliplr(base), k).copy())
            for name, img in copies.items():
                img.save(tmp_path / name)
            leaf.save(tmp_path / "recompressed.jpg", quality=90)

            hashes = {p.name: compute_image_hash(p) for p in tmp_path.iterdir()}
            same = {h for n, h in hashes.items() if n != "other.png"}
            self.assertEqual(len(same), 1, hashes)
            self.assertNotEqual(hashes["other.png"], hashes["original.png"])
            self.assertEqual(compute_image_hash(tmp_path / "missing.png"), "")

    def test_hash_grouped_split_and_no_leakage(self):
        from src.data import (
            calculate_class_weights,
            preprocess_pil_image,
            scan_and_catalog_dataset,
            split_dataset,
            verify_no_leakage,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(123)
            for cls_name in ("Apple___Apple_scab", "Apple___healthy", "Tomato___healthy"):
                cls_dir = root / cls_name
                cls_dir.mkdir(parents=True)
                for i in range(10):
                    arr = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
                    Image.fromarray(arr).save(cls_dir / f"img_{i}.png")
                    if i == 0:
                        # Add an exact duplicate of img_0; must stay in the same split
                        Image.fromarray(arr).save(cls_dir / "img_0_dup.png")

            df = scan_and_catalog_dataset(root)
            self.assertEqual(len(df), 33)

            train_df, val_df, test_df = split_dataset(df, random_state=42)
            report = verify_no_leakage(train_df, val_df, test_df)
            self.assertTrue(report["is_leak_free"])
            self.assertEqual(report["path_overlap"], {"train_val": 0, "train_test": 0, "val_test": 0})
            self.assertEqual(report["hash_overlap"], {"train_val": 0, "train_test": 0, "val_test": 0})

            cw = calculate_class_weights(train_df)
            self.assertEqual(len(cw), 3)

            sample_tensor = preprocess_pil_image(train_df.iloc[0]["filepath"], target_size=(224, 224))
            self.assertEqual(sample_tensor.shape, (1, 224, 224, 3))
            self.assertGreaterEqual(float(sample_tensor.min()), 0.0)
            self.assertLessEqual(float(sample_tensor.max()), 1.0)

    def test_subsample_split_is_stratified_and_repeatable(self):
        import pandas as pd
        from src.data import subsample_split

        frame = pd.DataFrame({"filepath": [f"{i}.png" for i in range(46)], "class_idx": [0] * 40 + [1] * 6})
        frame["label"] = frame["class_idx"].map({0: "a", 1: "b"})
        part = subsample_split(frame, 0.25, random_state=1)
        self.assertEqual(part["class_idx"].value_counts().to_dict(), {0: 10, 1: 2})
        self.assertTrue(part.equals(subsample_split(frame, 0.25, random_state=1)))
        with self.assertRaises(ValueError):
            subsample_split(frame, 0.0)

    def test_dataframe_sequence_and_config_merge(self):
        from src.data import create_dataframe_sequences, scan_and_catalog_dataset, split_dataset
        from src.train import load_experiment_config

        merged = load_experiment_config(REPO_ROOT / "configs" / "model_c_finetune.yaml")
        self.assertEqual(merged["seeds"], [42, 123, 999])
        self.assertEqual(merged["model"]["architecture"], "resnet50")
        self.assertFalse(merged["model"]["freeze_base"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            for cls_name in ("Apple___Apple_scab", "Apple___healthy", "Tomato___healthy"):
                cls_dir = root / cls_name
                cls_dir.mkdir(parents=True)
                for i in range(8):
                    Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(cls_dir / f"s_{i}.png")

            df = scan_and_catalog_dataset(root)
            train_df, val_df, test_df = split_dataset(df, random_state=42)
            train_seq, val_seq, test_seq = create_dataframe_sequences(
                train_df, val_df, test_df, target_size=(64, 64), batch_size=4, augment=True, seed=42
            )
            bx, by = next(train_seq)
            self.assertEqual(bx.shape[1:], (64, 64, 3))
            self.assertEqual(by.shape[1:], (3,))
            self.assertGreaterEqual(float(bx.min()), 0.0)
            self.assertLessEqual(float(bx.max()), 1.0)
            train_seq.reset()
            self.assertEqual(len(val_seq.classes), len(val_df))
            self.assertEqual(len(test_seq.classes), len(test_df))

    def test_experiments_cli_and_dev_study_dispatch(self):
        from src.utils.config import TEAM_MEMBERS, resolve_default_author
        from src.utils.experiments import ALL_STUDIES, _build_arg_parser, run_baselines_study

        self.assertEqual(len(TEAM_MEMBERS), 6)
        self.assertEqual(resolve_default_author("lr"), "Shahd Emad Eldeen Mossad")
        self.assertEqual(resolve_default_author("class_weights"), "Adham Mohamed Waheed")
        self.assertEqual(resolve_default_author("lr", "Custom Author"), "Custom Author")

        parser = _build_arg_parser()
        parsed = parser.parse_args([
            "--author", "Khaled Mohamed Ahmed",
            "--study", "baselines",
            "--data-zip", "Plant_leaf_diseases_dataset_with_augmentation.zip",
        ])
        self.assertEqual(parsed.author, "Khaled Mohamed Ahmed")
        self.assertEqual(parsed.study, "baselines")
        self.assertEqual(parsed.data_zip, "Plant_leaf_diseases_dataset_with_augmentation.zip")
        self.assertIn("multiseed", ALL_STUDIES)
        self.assertIn("dev_eval", ALL_STUDIES)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_root = tmp_path / "raw"
            proc_root = tmp_path / "processed"
            rng = np.random.default_rng(9)
            for cls_name in ("Apple___Apple_scab", "Apple___healthy", "Tomato___healthy"):
                cls_dir = raw_root / cls_name
                cls_dir.mkdir(parents=True)
                for idx in range(7):
                    Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(cls_dir / f"img_{idx}.png")

            log_file = tmp_path / "experiment_log.csv"
            cfg = {
                "random_seed": 42,
                "data": {
                    "raw_dir": str(raw_root),
                    "processed_dir": str(proc_root),
                    "num_classes": 3,
                    "splits": {"train": 0.70, "val": 0.15, "test": 0.15},
                },
                "output": {"eval_dir": str(tmp_path / "eval")},
            }
            df_res = run_baselines_study(
                cfg,
                author="Khaled Mohamed Ahmed",
                log_path=log_file,
                baseline_csv=tmp_path / "baseline_comparison.csv",
            )
            self.assertEqual(len(df_res), 2)
            self.assertTrue((tmp_path / "baseline_comparison.csv").is_file())
            self.assertTrue((proc_root / "train.csv").is_file())
            self.assertTrue((proc_root / "val.csv").is_file())
            with open(log_file, "r", encoding="utf-8") as handle:
                logged = list(csv.DictReader(handle))
            self.assertEqual(len(logged), 2)
            self.assertEqual({r["author"] for r in logged}, {"Khaled Mohamed Ahmed"})

    def test_corrupted_duplicates_and_image_properties(self):
        from src.data import (
            analyze_image_properties,
            find_corrupted_images,
            find_duplicates,
            scan_and_catalog_dataset,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cls_dir = root / "Apple___healthy"
            cls_dir.mkdir(parents=True)
            img_arr = np.full((32, 32, 3), 120, dtype=np.uint8)
            Image.fromarray(img_arr).save(cls_dir / "a.png")
            Image.fromarray(img_arr).save(cls_dir / "b_dup.png")
            (cls_dir / "corrupt.jpg").write_bytes(b"corrupted-bytes")

            corrupted = find_corrupted_images(root)
            self.assertEqual(len(corrupted), 1)
            dups, skip = find_duplicates(root)
            self.assertEqual(len(dups), 1)
            self.assertEqual(len(skip), 1)

            df = scan_and_catalog_dataset(root, skip_corrupted=True, skip_exact_duplicates=True)
            self.assertEqual(len(df), 1)
            props = analyze_image_properties(df, max_samples=5, random_state=42)
            self.assertEqual(len(props), 1)
            self.assertEqual(int(props.iloc[0]["width"]), 32)

    @unittest.skipUnless(HAS_PANDAS and HAS_SKLEARN, "pandas and scikit-learn are required")
    def test_multi_seed_resume_loads_finished_seeds(self):
        """--multi-seed --resume loads finished seeds and still picks the best one by validation macro-F1."""
        from src.train import run_multi_seed_training

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            seed_dir = tmp_path / "ckpt" / "seeds"
            exp_dir = tmp_path / "experiments"
            seed_dir.mkdir(parents=True)
            exp_dir.mkdir()
            config = {
                "experiment_name": "exp",
                "seeds": [1, 2],
                "output": {
                    "checkpoints_dir": str(tmp_path / "ckpt"),
                    "experiments_log_path": str(exp_dir / "experiment_log.csv"),
                },
            }
            for seed, f1 in ((1, 0.80), (2, 0.90)):
                model_file = seed_dir / f"exp_seed{seed}.keras"
                model_file.write_bytes(f"model{seed}".encode())
                (exp_dir / f"exp_seed{seed}_result.json").write_text(
                    json.dumps({"seed": seed, "model_path": str(model_file), "val_macro_f1": f1,
                                "val_loss": 0.1, "val_accuracy": f1}),
                    encoding="utf-8",
                )
            final_model = tmp_path / "final.keras"
            summary = run_multi_seed_training(config, final_model_path=final_model, resume=True)

            self.assertEqual(summary["best_seed"], 2)
            self.assertEqual(final_model.read_bytes(), b"model2")
            self.assertAlmostEqual(summary["val_macro_f1_mean"], 0.85)
            self.assertAlmostEqual(summary["val_macro_f1_std"], 0.05)
            self.assertTrue((exp_dir / "exp_multiseed_summary.json").is_file())

    @unittest.skipUnless(HAS_PANDAS and HAS_SKLEARN, "pandas and scikit-learn are required")
    def test_ablation_reuses_logged_model_a_reference(self):
        """--reuse-reference reads the Model A run from the log and its files instead of training it again."""
        import pandas as pd

        from src.train import append_experiment_log
        from src.utils.experiments import CONFIG_STUDIES, REFERENCE_CONFIG, _load_logged_reference_run

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_csv = tmp_path / "experiment_log.csv"
            config = {"experiment_name": REFERENCE_CONFIG, "output": {"experiments_log_path": str(log_csv)}}
            append_experiment_log(
                {"run_id": "A_final", "author": "Khaled Mohamed Ahmed", "random_seed": 42, "augmentation": True,
                 "class_weights": True, "epochs": 2, "parameters": 10, "training_time_sec": 5.0,
                 "train_loss": 1.0, "train_acc": 0.5, "val_loss": 0.9, "val_acc": 0.6, "val_macro_f1": 0.55},
                log_path=log_csv,
            )
            pd.DataFrame({"epoch": [0, 1], "loss": [2.0, 1.0], "accuracy": [0.3, 0.5],
                          "val_loss": [1.5, 0.9], "val_accuracy": [0.4, 0.6]}).to_csv(
                tmp_path / f"{REFERENCE_CONFIG}_seed42_epochs.csv", index=False)
            pd.DataFrame({"class_name": ["a"], "recall": [0.5], "support": [3]}).to_csv(
                tmp_path / f"{REFERENCE_CONFIG}_seed42_per_class_val.csv", index=False)

            reference = next(r for r in CONFIG_STUDIES["class_weights"].runs if r.config == REFERENCE_CONFIG)
            result = _load_logged_reference_run(reference, config, "A_final")

            self.assertEqual(result["run_id"], reference.run_id)
            self.assertAlmostEqual(result["val_macro_f1"], 0.55)
            self.assertEqual(result["history"]["val_loss"], [1.5, 0.9])
            logged = pd.read_csv(log_csv)
            self.assertEqual(list(logged["run_id"]), ["A_final", reference.run_id])
            self.assertEqual(logged.iloc[-1]["author"], "Khaled Mohamed Ahmed")
            self.assertIn("reuses run A_final", logged.iloc[-1]["notes"])

            with self.assertRaises(RuntimeError):
                _load_logged_reference_run(reference, config, "NOT_LOGGED")
            pd.DataFrame({"epoch": [0], "loss": [2.0]}).to_csv(
                tmp_path / f"{REFERENCE_CONFIG}_seed42_epochs.csv", index=False)
            with self.assertRaises(RuntimeError):  # epoch file from another run
                _load_logged_reference_run(reference, config, "A_final")

    def test_reproduce_helpers_and_train_overrides(self):
        from src.train import EXPERIMENT_LOG_COLUMNS, _apply_cli_overrides, _build_arg_parser, append_experiment_log
        from src.utils.reproduce import compare_with_reference, ensure_model

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ref_path = tmp_path / "test_metrics.json"
            ref_path.write_text(
                json.dumps({"accuracy": 0.95, "macro_f1": 0.94, "macro_precision": 0.93, "macro_recall": 0.94, "macro_auc": 0.99}),
                encoding="utf-8",
            )
            self.assertTrue(
                compare_with_reference(
                    {"accuracy": 0.9504, "macro_f1": 0.9401, "macro_precision": 0.93, "macro_recall": 0.94, "macro_auc": 0.99},
                    ref_path,
                )
            )
            self.assertFalse(
                compare_with_reference(
                    {"accuracy": 0.80, "macro_f1": 0.94, "macro_precision": 0.93, "macro_recall": 0.94, "macro_auc": 0.99},
                    ref_path,
                )
            )
            with self.assertRaises(FileNotFoundError):
                ensure_model(tmp_path / "missing.keras", "")

            log_csv = tmp_path / "experiment_log.csv"
            append_experiment_log({"run_id": "TEST_1", "author": "Omar Hany Adel", "val_macro_f1": 0.91}, log_path=log_csv)
            with open(log_csv, "r", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, EXPERIMENT_LOG_COLUMNS)
                rows = list(reader)
            self.assertEqual(rows[0]["run_id"], "TEST_1")

        args = _build_arg_parser().parse_args([
            "--learning-rate", "0.0005",
            "--batch-size", "16",
            "--optimizer", "sgd_momentum",
            "--epochs", "4",
            "--no-augment",
            "--no-class-weights",
        ])
        cfg = _apply_cli_overrides({"data": {}, "model": {}, "training": {}}, args)
        self.assertEqual(cfg["training"]["learning_rate"], 0.0005)
        self.assertEqual(cfg["training"]["batch_size"], 16)
        self.assertEqual(cfg["training"]["optimizer"], "sgd_momentum")
        self.assertFalse(cfg["data"]["augmentation"]["enable"])
        self.assertFalse(cfg["data"]["use_class_weights"])


if __name__ == "__main__":
    unittest.main()
