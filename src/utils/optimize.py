"""
src/utils/optimize.py
Owners: Mohamed Yasser Mohamed (24100631 — Deployment & Inference Optimization)
        & Omar Hany Adel (24100597 — Tech Lead, Bonus Model-Size & Speed Track)
Work Package: Post-training TFLite export (FP32, Float16, Dynamic-Range INT8) and
measured latency / disk-footprint / accuracy-retention benchmarking against Keras.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src.data import preprocess_pil_image, resolve_path_column
from src.utils.config import PROJECT_ROOT
import src.models  # noqa: F401 - ensures custom ImageNetPreprocessLayer registration


# Runs in a child process: some Windows TensorFlow builds abort inside the native TFLite
# converter, and a crash there must not take the caller down with it.
_CONVERT_SCRIPT = """
import json
import sys
import numpy as np
import tensorflow as tf
import src.models  # registers ImageNetPreprocessLayer for load_model

model_path, out_path, options_json = sys.argv[1:]
options = json.loads(options_json)
model = tf.keras.models.load_model(model_path, compile=False)
model.export(model_path + "_saved")
converter = tf.lite.TFLiteConverter.from_saved_model(model_path + "_saved")
if options["optimize"]:
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
if options["float16"]:
    converter.target_spec.supported_types = [tf.float16]
if options["calibration_path"]:
    samples = np.load(options["calibration_path"])
    converter.representative_dataset = lambda: ([sample[None]] for sample in samples)
with open(out_path, "wb") as handle:
    handle.write(converter.convert())
"""


def _convert_single_tflite(
    model: Any,
    out_path: Path,
    optimize: bool = False,
    float16: bool = False,
    calibration_samples: Optional[np.ndarray] = None,
) -> Path:
    """Converts a Keras model to a TFLite file; calibration_samples enables calibrated INT8."""
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="plantvillage_tflite_") as tmp:
        temp_model = Path(tmp) / "model.keras"
        model.save(str(temp_model), include_optimizer=False)
        calibration_path = ""
        if calibration_samples is not None:
            calibration_path = str(Path(tmp) / "calibration.npy")
            np.save(calibration_path, calibration_samples)
        options = {"optimize": optimize, "float16": float16, "calibration_path": calibration_path}
        completed = subprocess.run(
            [sys.executable, "-c", _CONVERT_SCRIPT, str(temp_model), str(out_path), json.dumps(options)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=600,
        )
        if completed.returncode != 0 or not out_path.is_file():
            detail = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(f"TFLite conversion exited with code {completed.returncode}. {detail[-1000:]}")
    return out_path


def export_tflite_variants(
    model_path: str | Path,
    output_dir: str | Path = "models/optimized",
    representative_csv: Optional[str | Path] = None,
    representative_samples: int = 64,
    include_full_int8: bool = False,
) -> Dict[str, Path]:
    """Exports FP32, Float16, and Dynamic-INT8 TFLite models from a Keras checkpoint."""
    import tensorflow as tf

    src_model = Path(model_path)
    if not src_model.is_file():
        raise FileNotFoundError(f"Keras model not found: {src_model}")

    model = tf.keras.models.load_model(str(src_model))
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = src_model.stem

    variants: Dict[str, Path] = {
        "TFLite FP32": _convert_single_tflite(model, out_root / f"{stem}_fp32.tflite"),
        "TFLite Float16": _convert_single_tflite(
            model,
            out_root / f"{stem}_fp16.tflite",
            optimize=True,
            float16=True,
        ),
        "TFLite Dynamic INT8": _convert_single_tflite(
            model,
            out_root / f"{stem}_dynamic_int8.tflite",
            optimize=True,
        ),
    }

    if include_full_int8 and representative_csv and Path(representative_csv).is_file():
        rep_df = pd.read_csv(representative_csv)
        path_col = resolve_path_column(rep_df)
        target_size = (224, 224)
        if len(model.input_shape) >= 3 and model.input_shape[1] and model.input_shape[2]:
            target_size = (int(model.input_shape[1]), int(model.input_shape[2]))
        rep_paths = list(
            rep_df[path_col].sample(n=min(max(1, int(representative_samples)), len(rep_df)), random_state=42)
        )

        calibration_samples = np.concatenate([
            preprocess_pil_image(path, target_size=target_size, add_batch_dim=True).astype(np.float32)
            for path in rep_paths
        ])

        try:
            variants["TFLite Calibrated INT8"] = _convert_single_tflite(
                model,
                out_root / f"{stem}_calibrated_int8.tflite",
                optimize=True,
                calibration_samples=calibration_samples,
            )
        except Exception as exc:
            print(f"Skipping Calibrated INT8 export ({exc}); continuing with FP32/Float16/Dynamic INT8.")

    return variants


def _prepare_tflite_tensor(tensor: np.ndarray, input_details: Dict[str, Any]) -> np.ndarray:
    """Casts or quantizes a float32 batch tensor to the TFLite input tensor specification."""
    in_dtype = input_details["dtype"]
    if in_dtype in (np.int8, np.uint8):
        scale, zero_point = input_details.get("quantization", (0.0, 0))
        if scale and scale > 0:
            q = np.round(tensor / float(scale) + float(zero_point))
            info = np.iinfo(in_dtype)
            return np.clip(q, info.min, info.max).astype(in_dtype)
    return tensor.astype(in_dtype)


def _decode_tflite_tensor(raw: np.ndarray, output_details: Dict[str, Any]) -> np.ndarray:
    """Dequantizes int8/uint8 TFLite outputs back to float32."""
    out_dtype = output_details["dtype"]
    if out_dtype in (np.int8, np.uint8):
        scale, zero_point = output_details.get("quantization", (0.0, 0))
        if scale and scale > 0:
            return (raw.astype(np.float32) - float(zero_point)) * float(scale)
    return np.asarray(raw, dtype=np.float32)


def predict_tflite_dataframe(
    tflite_path: str | Path,
    eval_df: pd.DataFrame,
    target_size: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, float]:
    """Runs single-image TFLite inference across eval_df and returns probabilities and avg ms."""
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    in_shape = input_details["shape"]
    eff_size = target_size or (int(in_shape[1]), int(in_shape[2]))
    path_col = resolve_path_column(eval_df)

    probs_list: List[np.ndarray] = []
    infer_ms_list: List[float] = []

    paths = list(eval_df[path_col])
    if paths:
        warmup = _prepare_tflite_tensor(
            preprocess_pil_image(paths[0], target_size=eff_size, add_batch_dim=True),
            input_details,
        )
        interpreter.set_tensor(input_details["index"], warmup)
        interpreter.invoke()

    for img_path in paths:
        tensor = _prepare_tflite_tensor(
            preprocess_pil_image(img_path, target_size=eff_size, add_batch_dim=True),
            input_details,
        )
        t0 = time.perf_counter()
        interpreter.set_tensor(input_details["index"], tensor)
        interpreter.invoke()
        out = _decode_tflite_tensor(interpreter.get_tensor(output_details["index"])[0], output_details)
        infer_ms_list.append((time.perf_counter() - t0) * 1000.0)
        probs_list.append(out)

    avg_infer_ms = float(np.mean(infer_ms_list)) if infer_ms_list else 0.0
    return np.vstack(probs_list), avg_infer_ms


def build_optimization_table(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Computes size reduction, speedup, throughput, and agreement columns from benchmark records."""
    df = pd.DataFrame(records)
    if df.empty:
        return df

    base_row = df.iloc[0]
    base_size = max(float(base_row["model_size_mb"]), 1e-9)
    base_ms = max(float(base_row["avg_inference_ms"]), 1e-9)
    base_acc = float(base_row["accuracy"])
    base_f1 = float(base_row["macro_f1"])

    df["size_reduction_pct"] = ((1.0 - (df["model_size_mb"] / base_size)) * 100.0).round(2)
    df["speedup_vs_keras"] = (base_ms / df["avg_inference_ms"].clip(lower=1e-6)).round(2)
    df["throughput_img_sec"] = (1000.0 / df["avg_inference_ms"].clip(lower=1e-6)).round(1)
    df["accuracy_delta"] = (df["accuracy"] - base_acc).round(4)
    df["macro_f1_delta"] = (df["macro_f1"] - base_f1).round(4)
    return df


def plot_optimization_comparison(
    bench_df: pd.DataFrame,
    output_path: str | Path = "experiments/curves/optimization_size_speed.png",
) -> Path:
    """Plots Disk Footprint vs. Per-Sample Latency & Macro-F1 across model formats."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    labels = bench_df["variant"].astype(str).tolist()
    sizes = bench_df["model_size_mb"].astype(float).tolist()
    latencies = bench_df["avg_inference_ms"].astype(float).tolist()
    f1s = bench_df["macro_f1"].astype(float).tolist()

    fig = Figure(figsize=(12.5, 4.8))
    ax1, ax2 = fig.subplots(1, 2)
    x = np.arange(len(labels))
    colors = ["#1b4332", "#2d6a4f", "#40916c", "#52b788", "#74c69d"][: len(labels)]

    bars1 = ax1.bar(x, sizes, color=colors, edgecolor="#081c15", linewidth=0.8)
    ax1.set_title("Model Footprint on Disk (Lower is Smaller)", fontweight="bold")
    ax1.set_ylabel("Size (MB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.grid(axis="y", alpha=0.25)
    for bar, sz in zip(bars1, sizes):
        ax1.text(bar.get_x() + bar.get_width() / 2, sz, f"{sz:.2f} MB", ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(x, latencies, color=colors, edgecolor="#081c15", linewidth=0.8)
    ax2.set_title("CPU Inference Latency & Macro-F1 Retention", fontweight="bold")
    ax2.set_ylabel("Avg Latency / Image (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right")
    ax2.grid(axis="y", alpha=0.25)
    for bar, ms, f1 in zip(bars2, latencies, f1s):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            ms,
            f"{ms:.1f} ms\n(F1 {f1:.3f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    fig.savefig(out, dpi=220)
    print(f"Saved optimization benchmark chart to {out}")
    return out


def run_optimization_benchmark(
    model_path: str | Path = "models/plant_disease_model.keras",
    test_csv: str | Path = "data/processed/test.csv",
    class_names_path: str | Path = "models/class_names.json",
    output_dir: str | Path = "models/optimized",
    benchmark_csv: str | Path = "experiments/optimization_benchmark.csv",
    plot_path: str | Path = "experiments/curves/optimization_size_speed.png",
    train_csv: Optional[str | Path] = "data/processed/train.csv",
    max_samples: Optional[int] = None,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Exports TFLite variants and benchmarks size, latency, Macro-F1, and FP32 agreement."""
    import tensorflow as tf
    from src.evaluate import _predict_keras_checkpoint

    src_model = Path(model_path)
    test_df = pd.read_csv(test_csv).reset_index(drop=True)
    if max_samples is not None and max_samples > 0:
        # The split CSV is ordered by class: a random sample covers all classes, head() only the first few.
        count = min(int(max_samples), len(test_df))
        test_df = test_df.sample(n=count, random_state=42).reset_index(drop=True)

    with open(class_names_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    # Measure single-image Keras latency fairly alongside batch-1 TFLite execution
    keras_model = tf.keras.models.load_model(str(src_model))
    target_size = (224, 224)
    if len(keras_model.input_shape) >= 3 and keras_model.input_shape[1] and keras_model.input_shape[2]:
        target_size = (int(keras_model.input_shape[1]), int(keras_model.input_shape[2]))

    path_col = resolve_path_column(test_df)
    timing_paths = list(test_df[path_col].head(64))
    sample_tensors = [
        preprocess_pil_image(p, target_size=target_size, add_batch_dim=True)
        for p in timing_paths
    ]
    # Warm up one forward pass before timing single-image latency
    if sample_tensors:
        _ = keras_model.predict(sample_tensors[0], verbose=0)
    keras_times: List[float] = []
    for t in sample_tensors:
        t0 = time.perf_counter()
        _ = keras_model.predict(t, verbose=0)
        keras_times.append((time.perf_counter() - t0) * 1000.0)
    single_keras_ms = float(np.mean(keras_times)) if keras_times else 0.0

    y_true, keras_probs, _, keras_size_mb = _predict_keras_checkpoint(
        model_file=src_model,
        test_df=test_df,
        class_names=class_names,
        batch_size=batch_size,
        target_size=target_size,
    )
    keras_pred = np.argmax(keras_probs, axis=1)

    records: List[Dict[str, Any]] = [
        {
            "variant": f"Keras FP32 ({src_model.stem})",
            "artifact_path": src_model.name,
            "model_size_mb": round(keras_size_mb, 3),
            "avg_inference_ms": round(single_keras_ms, 3),
            "accuracy": round(float(accuracy_score(y_true, keras_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, keras_pred, average="macro", zero_division=0)), 4),
            "macro_recall": round(float(recall_score(y_true, keras_pred, average="macro", zero_division=0)), 4),
            "agreement_with_keras_pct": 100.0,
            "mean_max_prob_diff": 0.0,
            "samples_evaluated": int(len(y_true)),
        }
    ]

    variants = export_tflite_variants(
        model_path=src_model,
        output_dir=output_dir,
        representative_csv=train_csv,
        include_full_int8=bool(train_csv and Path(train_csv).is_file()),
    )
    for variant_name, tflite_file in variants.items():
        t_probs, t_ms = predict_tflite_dataframe(tflite_file, test_df, target_size=target_size)
        t_pred = np.argmax(t_probs, axis=1)
        agree_pct = float(np.mean(t_pred == keras_pred) * 100.0)
        prob_diff = float(np.mean(np.max(np.abs(t_probs - keras_probs), axis=1)))
        records.append({
            "variant": variant_name,
            "artifact_path": tflite_file.name,
            "model_size_mb": round(tflite_file.stat().st_size / (1024 * 1024), 3),
            "avg_inference_ms": round(t_ms, 3),
            "accuracy": round(float(accuracy_score(y_true, t_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, t_pred, average="macro", zero_division=0)), 4),
            "macro_recall": round(float(recall_score(y_true, t_pred, average="macro", zero_division=0)), 4),
            "agreement_with_keras_pct": round(agree_pct, 2),
            "mean_max_prob_diff": round(prob_diff, 6),
            "samples_evaluated": int(len(y_true)),
        })

    bench_df = build_optimization_table(records)
    csv_out = Path(benchmark_csv)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    bench_df.to_csv(csv_out, index=False)
    print(f"Saved optimization benchmark table to {csv_out}")
    print(bench_df[["variant", "model_size_mb", "size_reduction_pct", "avg_inference_ms", "speedup_vs_keras", "accuracy", "macro_f1", "agreement_with_keras_pct"]])
    plot_optimization_comparison(bench_df, output_path=plot_path)
    return bench_df


def main() -> None:
    """CLI entry point for TFLite quantization and latency/footprint benchmarking."""
    parser = argparse.ArgumentParser(description="PlantVillage Model-Size & Speed Optimization Benchmark")
    parser.add_argument("--model", type=str, default="models/plant_disease_model.keras", help="Path to trained .keras model")
    parser.add_argument("--test-csv", type=str, default="data/processed/test.csv", help="Path to test split CSV")
    parser.add_argument("--train-csv", type=str, default="data/processed/train.csv", help="Optional train CSV for INT8 calibration")
    parser.add_argument("--class-names", type=str, default="models/class_names.json", help="Path to class names JSON")
    parser.add_argument("--output-dir", type=str, default="models/optimized", help="Output directory for .tflite artifacts")
    parser.add_argument("--benchmark-csv", type=str, default="experiments/optimization_benchmark.csv", help="CSV path for measurements")
    parser.add_argument("--plot-path", type=str, default="experiments/curves/optimization_size_speed.png", help="Plot path for size vs speed chart")
    parser.add_argument("--max-samples", type=int, default=200, help="Max test samples to time per variant (use 0 for all)")
    args = parser.parse_args()

    max_samples = None if args.max_samples == 0 else args.max_samples
    run_optimization_benchmark(
        model_path=args.model,
        test_csv=args.test_csv,
        class_names_path=args.class_names,
        output_dir=args.output_dir,
        benchmark_csv=args.benchmark_csv,
        plot_path=args.plot_path,
        train_csv=args.train_csv,
        max_samples=max_samples,
    )


if __name__ == "__main__":
    main()
