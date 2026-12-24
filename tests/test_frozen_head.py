"""
tests/test_frozen_head.py
Dataset location, portable paths, resumable feature cache and the classifier-head study.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import config as cfg  # noqa: E402


class TestDatasetLocation(unittest.TestCase):
    """The dataset may live outside the repository without its path entering committed files."""

    def test_environment_variable_and_explicit_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {cfg.DATA_DIR_ENV: tmp}):
                self.assertEqual(cfg.resolve_raw_dir(), Path(tmp))
                other = Path(tmp) / "other"
                self.assertEqual(cfg.resolve_raw_dir(other), other)

    def test_portable_path_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "Apple___healthy" / "leaf.JPG"
            image.parent.mkdir()
            image.touch()
            with mock.patch.dict(os.environ, {cfg.DATA_DIR_ENV: tmp}):
                self.assertEqual(cfg.portable_path(image), "Apple___healthy/leaf.JPG")
                self.assertEqual(cfg.locate_image("Apple___healthy/leaf.JPG"), image)
        self.assertEqual(cfg.portable_path(REPO_ROOT / "models" / "class_names.json"), "models/class_names.json")

    def test_committed_results_hold_no_personal_paths(self):
        files = [REPO_ROOT / "models" / "preprocessing_config.json"]
        for pattern in ("*.csv", "*.json"):
            files += (REPO_ROOT / "experiments").rglob(pattern)
        leaking = [str(f) for f in files if "Users" in f.read_text(encoding="utf-8", errors="ignore")]
        self.assertEqual(leaking, [])


class TestWebDemo(unittest.TestCase):
    """The Vercel function cannot import src.data, so its own preprocessing must stay identical."""

    def test_preprocessing_matches_the_project(self):
        import importlib.util

        from PIL import Image

        from src.data import preprocess_pil_image

        spec = importlib.util.spec_from_file_location("web_predict", REPO_ROOT / "web" / "api" / "predict.py")
        web = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(web)
        pixels = np.random.default_rng(0).integers(0, 256, (300, 411, 3), dtype=np.uint8)
        for image in (Image.fromarray(pixels), Image.fromarray(pixels).convert("RGBA"), Image.fromarray(pixels[..., 0])):
            np.testing.assert_array_equal(web.preprocess(image), preprocess_pil_image(image))


class TestFeatureCache(unittest.TestCase):
    """An interrupted extraction continues, and a partial training cache is a usable random sample."""

    def test_cache_survives_a_second_dataset_copy(self):
        from src.utils import feature_cache as fc

        with tempfile.TemporaryDirectory() as tmp:
            home, repo = Path(tmp) / "home" / "plantvillage", Path(tmp) / "repo" / "plantvillage"
            (home.parent / "_features").mkdir(parents=True)
            with mock.patch.object(fc, "HOME_RAW_DIR", home), mock.patch.object(fc, "resolve_raw_dir", lambda: repo):
                self.assertEqual(fc.cache_dir(), home.parent / "_features")

    def test_resume_partial_and_stale_cache(self):
        from src.utils import feature_cache as fc

        class FakeExtractor:
            """Returns the image index stored in its first pixel, and fails after a set number of calls."""

            output_shape = (None, 1)

            def __init__(self, fail_after=None):
                self.calls, self.fail_after = 0, fail_after

            def predict_on_batch(self, batch):
                if self.calls == self.fail_after:
                    raise KeyboardInterrupt
                self.calls += 1
                return batch[:, 0, 0, :1]

        with tempfile.TemporaryDirectory() as tmp:
            n = 20
            csv = Path(tmp) / "train.csv"
            frame = pd.DataFrame({"filepath": [f"c/{i}.jpg" for i in range(n)], "class_idx": range(n)})
            frame.to_csv(csv, index=False)
            load = lambda p, add_batch_dim: np.full((2, 2, 3), float(Path(p).stem), np.float32)  # noqa: E731
            with mock.patch.object(fc, "cache_dir", lambda: Path(tmp)), \
                    mock.patch.object(fc, "preprocess_pil_image", load), \
                    mock.patch.object(fc, "BLOCK_SIZE", 8), mock.patch.object(fc, "BATCH_SIZE", 4):
                with self.assertRaises(KeyboardInterrupt):
                    fc.extract_split(csv, "train", extractor=FakeExtractor(fail_after=3))
                with self.assertRaises(FileNotFoundError):
                    fc.load_split(csv, "train")
                x, y = fc.load_split(csv, "train", allow_partial=True)
                self.assertEqual(len(y), 8)
                np.testing.assert_array_equal(x[:, 0], y)

                resumed = FakeExtractor()
                fc.extract_split(csv, "train", extractor=resumed)
                self.assertEqual(resumed.calls, 3)  # the 12 remaining images only
                x, y = fc.load_split(csv, "train")
                np.testing.assert_array_equal(x[:, 0], np.arange(n))

                frame.iloc[::-1].to_csv(csv, index=False)
                with self.assertRaises(FileNotFoundError):
                    fc.load_split(csv, "train")


class TestExperimentLog(unittest.TestCase):
    """A log that is open in Excel must not lose a finished run."""

    def test_locked_log_keeps_the_run_and_merges_it_later(self):
        from src import train

        real_append = train._append_log_rows
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "experiment_log.csv"
            train.append_experiment_log({"run_id": "R1"}, log_path=log)

            def locked(rows, path):
                if path == log:
                    raise PermissionError
                real_append(rows, path)

            with mock.patch.object(train, "_append_log_rows", locked):
                train.append_experiment_log({"run_id": "R2"}, log_path=log)
            self.assertEqual(pd.read_csv(log)["run_id"].tolist(), ["R1"])
            train.append_experiment_log({"run_id": "R3"}, log_path=log)
            self.assertEqual(pd.read_csv(log)["run_id"].tolist(), ["R1", "R2", "R3"])
            self.assertEqual(len(list(Path(tmp).iterdir())), 1)


class TestHeadStudy(unittest.TestCase):
    """The study changes one factor at a time and selects on validation macro-F1."""

    def setUp(self):
        self.config = cfg.load_experiment_config(REPO_ROOT / "configs" / "frozen_head_study.yaml")

    def test_each_run_changes_one_factor(self):
        from src.utils.frozen_head import SECTION, with_factor

        for factor, values in self.config["study"].items():
            for value in values:
                changed = with_factor(self.config, factor, value)
                self.assertNotEqual(self.config[SECTION[factor]][factor], value)
                changed[SECTION[factor]][factor] = self.config[SECTION[factor]][factor]
                self.assertEqual(changed, self.config)

    def test_finished_run_matches_only_the_same_settings(self):
        from src import train
        from src.utils.frozen_head import finished_run, with_factor

        row = {
            "run_id": "R", "learning_rate": 0.001, "batch_size": 32, "optimizer": "adam", "dense_units": 512,
            "dropout_rate": 0.5, "class_weights": True, "epochs": 7, "random_seed": 42, "training_time_sec": 1.5,
            "train_loss": 0.2, "train_acc": 0.9, "val_loss": 0.1, "val_acc": 0.97, "val_macro_f1": 0.96,
            "notes": "Head on cached frozen features; 100 of 100 training images",
        }
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "log.csv"
            self.assertIsNone(finished_run(self.config, 42, "R", 100, log))
            train.append_experiment_log(row, log_path=log)
            self.assertEqual(finished_run(self.config, 42, "R", 100, log)["val_macro_f1"], 0.96)
            self.assertIsNone(finished_run(self.config, 42, "R", 50, log))
            self.assertIsNone(finished_run(self.config, 123, "R", 100, log))
            for factor, value in (("batch_size", 64), ("use_class_weights", False), ("optimizer", "sgd")):
                self.assertIsNone(finished_run(with_factor(self.config, factor, value), 42, "R", 100, log))

    def test_selection_uses_validation_macro_f1(self):
        from src.utils.frozen_head import select_config

        table = pd.DataFrame([
            {"factor": "reference", "batch_size": 32, "val_macro_f1": 0.90, "val_acc": 0.99},
            {"factor": "batch_size", "batch_size": 64, "val_macro_f1": 0.95, "val_acc": 0.90},
        ])
        self.assertEqual(select_config(self.config, table)["training"]["batch_size"], 64)
        table.loc[0, "val_macro_f1"] = 0.99
        self.assertEqual(select_config(self.config, table), self.config)


if __name__ == "__main__":
    unittest.main()
