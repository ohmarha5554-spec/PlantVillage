"""
app/app.py
Owner: Mohamed Yasser Mohamed (24100631) — Role 6: Evaluation & Deployment Engineer
Work Package: Live interactive Streamlit demo application built on top of src.predict,
covering live screening (.keras & .tflite), evaluation error analysis, and bonus tracks.
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import locate_image  # noqa: E402 - needs PROJECT_ROOT on sys.path

st.set_page_config(
    page_title="PlantVillage Leaf Disease Classifier",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2.5rem;
    }
    .main-header {
        font-size: 2.2rem;
        color: #1B5E20;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555;
        margin-bottom: 1rem;
    }
    div[data-testid="stMetric"] {
        background-color: #F4F8F5;
        border: 1px solid #DCE8DE;
        border-radius: 10px;
        padding: 12px 16px;
    }
    .healthy-badge {
        background-color: #e8f5e9;
        color: #2e7d32;
        padding: 6px 12px;
        border-radius: 16px;
        font-weight: bold;
    }
    .diseased-badge {
        background-color: #ffebee;
        color: #c62828;
        padding: 6px 12px;
        border-radius: 16px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# Below this top-1 confidence the app tells the user not to trust the diagnosis.
LOW_CONFIDENCE_THRESHOLD = 0.60


def _open_image(source):
    """Opens a leaf photo upright (phone EXIF rotation applied); returns None if unreadable."""
    try:
        return ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("This file could not be read as an image. Please choose another .jpg or .png photo.")
        return None


def parse_class_label(label: str):
    """Parses class name e.g. Tomato___Late_blight into (Crop, Disease)."""
    parts = label.split("___")
    crop = parts[0].replace("_", " ")
    disease = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
    return crop, disease


def _discover_models() -> list[Path]:
    """Finds saved .keras and optimized .tflite model checkpoints under models/."""
    models_dir = PROJECT_ROOT / "models"
    if not models_dir.exists():
        return []
    found = list(models_dir.glob("**/*.keras")) + list(models_dir.glob("**/*.tflite"))
    return sorted(
        {
            p
            for p in found
            if p.is_file() and "checkpoints" not in p.parts and "studies" not in p.parts
        }
    )


def _resolve_remote_model_url() -> str:
    """Resolves optional released model URL from env var, Streamlit secrets, or default_config.yaml."""
    env_url = os.environ.get("PLANTVILLAGE_MODEL_URL", "").strip()
    if env_url:
        return env_url
    try:
        # Reading st.secrets without a secrets.toml would print an error box in the page.
        has_secrets = st.secrets.load_if_toml_exists()
        secret_url = str(st.secrets.get("MODEL_URL", "")).strip() if has_secrets else ""
        if secret_url:
            return secret_url
    except Exception:
        pass
    cfg_path = PROJECT_ROOT / "configs" / "default_config.yaml"
    if cfg_path.is_file():
        try:
            import yaml

            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            return str(cfg.get("output", {}).get("final_model_url", "")).strip()
        except Exception:
            return ""
    return ""


def _download_remote_model(url: str, dest_path: Path) -> Path:
    """Streams a released model artifact to dest_path atomically for cloud deployments."""
    import requests

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    with requests.get(url, stream=True, timeout=180, allow_redirects=True) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as handle:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    tmp_path.replace(dest_path)
    return dest_path


def _discover_failure_cases() -> list[dict]:
    """Loads documented misclassified test samples from experiments/evaluation/**/misclassified_images.csv."""
    eval_root = PROJECT_ROOT / "experiments" / "evaluation"
    if not eval_root.is_dir():
        return []

    cases: list[dict] = []
    for csv_path in sorted(eval_root.rglob("misclassified_images.csv")):
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        if df.empty or "filepath" not in df.columns:
            continue
        model_tag = csv_path.parent.name if csv_path.parent != eval_root else "primary_model"
        for _, row in df.head(15).iterrows():
            resolved = None
            for col in ("demo_filepath", "filepath"):
                val = str(row.get(col, "")).strip()
                if not val or val.lower() == "nan":
                    continue
                candidate = locate_image(val)
                if candidate.is_file():
                    resolved = candidate
                    break
            if resolved is not None:
                cases.append({
                    "model_tag": model_tag,
                    "filepath": resolved,
                    "true_class": str(row.get("true_class", "Unknown")),
                    "predicted_class": str(row.get("predicted_class", "Unknown")),
                    "predicted_confidence": row.get("predicted_confidence"),
                    "true_class_prob": row.get("true_class_prob"),
                    "failure_category": str(row.get("failure_category", "Unknown")),
                    "failure_reason": str(row.get("failure_reason", "")),
                })
    return cases


def _discover_evaluation_dirs() -> dict[str, Path]:
    """Finds per-model evaluation artifact directories under experiments/evaluation/."""
    eval_root = PROJECT_ROOT / "experiments" / "evaluation"
    if not eval_root.is_dir():
        return {}

    discovered: dict[str, Path] = {}
    if (eval_root / "test_metrics.json").is_file():
        metrics = json.loads((eval_root / "test_metrics.json").read_text(encoding="utf-8"))
        discovered[metrics.get("model", "Primary Model")] = eval_root

    for sub in sorted(eval_root.iterdir()):
        if sub.is_dir() and (sub / "test_metrics.json").is_file():
            metrics = json.loads((sub / "test_metrics.json").read_text(encoding="utf-8"))
            discovered[metrics.get("model", sub.name)] = sub
    return discovered


def _render_evaluation_tab() -> None:
    """Renders held-out test metrics, confusion matrix, ROC curves, and error analysis."""
    eval_root = PROJECT_ROOT / "experiments" / "evaluation"
    comp_csv = eval_root / "test_model_comparison.csv"
    eval_dirs = _discover_evaluation_dirs()

    if not eval_dirs and not comp_csv.is_file():
        st.info(
            "No held-out test evaluation artifacts found in `experiments/evaluation/` yet. "
            "Run `python -m src.evaluate --all-models --include-baselines` (or "
            "`python -m src.evaluate --model models/plant_disease_model.keras --include-baselines`) "
            "to generate per-model Confusion Matrices, OvR ROC curves, and >= 20-sample error analysis."
        )
        return

    if comp_csv.is_file():
        st.subheader("Multi-Model Held-Out Test Comparison")
        st.dataframe(pd.read_csv(comp_csv), use_container_width=True)

    if not eval_dirs:
        return

    selected_label = st.selectbox("Select Evaluated Model", options=list(eval_dirs.keys()))
    model_eval_dir = eval_dirs[selected_label]
    metrics_data = json.loads((model_eval_dir / "test_metrics.json").read_text(encoding="utf-8"))

    def _fmt_metric(val) -> str:
        return f"{float(val):.4f}" if isinstance(val, (int, float)) else "—"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Macro-F1 (Primary)", _fmt_metric(metrics_data.get("macro_f1")))
    c2.metric("Accuracy", _fmt_metric(metrics_data.get("accuracy")))
    c3.metric("Macro ROC-AUC", _fmt_metric(metrics_data.get("macro_auc")))
    c4.metric("Micro ROC-AUC", _fmt_metric(metrics_data.get("micro_auc")))

    fig_col1, fig_col2 = st.columns(2)
    cm_path = model_eval_dir / "confusion_matrix.png"
    roc_path = model_eval_dir / "roc_curves.png"
    with fig_col1:
        if cm_path.is_file():
            st.image(str(cm_path), caption=f"Confusion Matrix — {selected_label}", use_container_width=True)
    with fig_col2:
        if roc_path.is_file():
            st.image(str(roc_path), caption=f"One-vs-Rest ROC Curves — {selected_label}", use_container_width=True)

    grid_path = model_eval_dir / "error_analysis_samples.png"
    if grid_path.is_file():
        st.subheader("Failure-Case Error Analysis (>= 20 Inspected Samples)")
        st.image(str(grid_path), caption=f"Error Analysis Grid — {selected_label}", use_container_width=True)

    err_summary = metrics_data.get("error_analysis", {})
    top_pair = err_summary.get("most_common_confusion") or {}
    if top_pair:
        st.warning(
            f"**Most Common Confusion:** `{top_pair.get('true_class')}` → "
            f"`{top_pair.get('predicted_class')}` ({top_pair.get('count')} samples, "
            f"{top_pair.get('failure_category')})\n\n"
            f"**Proposed Remediation:** {top_pair.get('proposed_fix')}"
        )

    pairs_csv = model_eval_dir / "confusion_pairs.csv"
    if pairs_csv.is_file():
        pairs_df = pd.read_csv(pairs_csv)
        if not pairs_df.empty:
            st.markdown("#### Top Confusion Pairs")
            st.dataframe(pairs_df.head(10), use_container_width=True)

    top20_csv = model_eval_dir / "failure_analysis_top20.csv"
    mis_csv = model_eval_dir / "misclassified_images.csv"
    failure_table_path = top20_csv if top20_csv.is_file() else mis_csv
    if failure_table_path.is_file():
        fail_df = pd.read_csv(failure_table_path)
        if not fail_df.empty:
            st.markdown("#### Inspected Failure Samples (Predicted Probabilities & Failure Reasons)")
            st.dataframe(fail_df.head(20), use_container_width=True)

    cls_report_csv = model_eval_dir / "classification_report.csv"
    if cls_report_csv.is_file():
        rep_df = pd.read_csv(cls_report_csv)
        first_col = rep_df.columns[0]
        class_rows = rep_df[~rep_df[first_col].astype(str).isin(["accuracy", "macro avg", "weighted avg"])].copy()
        if "f1-score" in class_rows.columns and not class_rows.empty:
            st.markdown("#### Lowest Per-Class F1-Score Classes")
            st.dataframe(class_rows.sort_values("f1-score", ascending=True).head(8), use_container_width=True)


def _render_bonus_tab() -> None:
    """Renders measured Bonus tracks: TFLite Optimization, PlantDoc Generalization, and CI."""
    st.subheader("1. Model-Size & Speed Optimization (TFLite FP32 / Float16 / INT8)")
    opt_csv = PROJECT_ROOT / "experiments" / "optimization_benchmark.csv"
    opt_png = PROJECT_ROOT / "experiments" / "curves" / "optimization_size_speed.png"
    if opt_csv.is_file():
        opt_df = pd.read_csv(opt_csv)
        if len(opt_df) >= 2:
            best_size_row = opt_df.loc[opt_df["model_size_mb"].idxmin()]
            best_speed_row = opt_df.loc[opt_df["avg_inference_ms"].idxmin()]
            k1, k2, k3 = st.columns(3)
            k1.metric(
                "Smallest Model Footprint",
                f"{best_size_row['model_size_mb']:.2f} MB",
                f"-{best_size_row.get('size_reduction_pct', 0):.1f}% vs Keras",
            )
            k2.metric(
                "Fastest CPU Inference",
                f"{best_speed_row['avg_inference_ms']:.1f} ms",
                f"{best_speed_row.get('speedup_vs_keras', 1):.2f}x speedup",
            )
            k3.metric(
                "Prediction Agreement",
                f"{best_size_row.get('agreement_with_keras_pct', 100.0):.2f}%",
                f"Macro-F1 delta {best_size_row.get('macro_f1_delta', 0.0):+.4f}",
            )
        st.dataframe(opt_df, use_container_width=True)
        if opt_png.is_file():
            st.image(str(opt_png), caption="Keras FP32 vs. TFLite Quantized Footprint & Latency", use_container_width=True)
    else:
        st.info(
            "Run `python -m src.utils.optimize --model models/plant_disease_model.keras "
            "--test-csv data/processed/test.csv --train-csv data/processed/train.csv` "
            "to export FP32/FP16/INT8 `.tflite` models and generate measured size/speed benchmarks."
        )

    st.markdown("---")
    st.subheader("2. Second-Dataset Cross-Domain Generalization (PlantDoc Field Images)")
    ext_dir = PROJECT_ROOT / "experiments" / "external_evaluation"
    ext_summary = ext_dir / "domain_shift_summary.csv"
    ext_png = ext_dir / "domain_shift_comparison.png"
    if ext_summary.is_file():
        st.dataframe(pd.read_csv(ext_summary), use_container_width=True)
        if ext_png.is_file():
            st.image(str(ext_png), caption="In-Domain PlantVillage vs. External Field PlantDoc", use_container_width=True)
        ext_cm = ext_dir / "confusion_matrix.png"
        ext_err = ext_dir / "error_analysis_samples.png"
        c_left, c_right = st.columns(2)
        with c_left:
            if ext_cm.is_file():
                st.image(str(ext_cm), caption="PlantDoc External Confusion Matrix", use_container_width=True)
        with c_right:
            if ext_err.is_file():
                st.image(str(ext_err), caption="PlantDoc External Error Cases", use_container_width=True)
    else:
        st.info(
            "Run `python data/download_data.py --source plantdoc` followed by "
            "`python -m src.evaluate --model models/plant_disease_model.keras --external-dataset data/external/plantdoc` "
            "to measure cross-domain field generalization."
        )

    st.markdown("---")
    st.subheader("3. Automated Unit Tests, CI & One-Command Reproducibility")
    st.markdown(
        "- **GitHub Actions CI (`.github/workflows/ci.yml`):** Runs `py_compile`, `src.utils.hand_counts`, "
        "`python -m unittest discover -s tests -v`, and `pytest -v` on every push and PR.\n"
        "- **One-Command Reproduction:** `python -m src.utils.reproduce` (fetches data & released model, "
        "rebuilds leak-free 70/15/15 split, evaluates once on `test.csv`, and prints `MATCH`/`DIFF`).\n"
        "- **Public Cloud Deploy Config:** Ready via `app/requirements.txt`, `requirements-demo.txt`, "
        "and `.streamlit/config.toml`."
    )


@st.cache_resource
def load_predictor(model_path_str: str):
    """Loads PlantDiseasePredictor for a trained model; returns None when no checkpoint exists."""
    model_path = Path(model_path_str)
    class_names_path = PROJECT_ROOT / "models" / "class_names.json"
    if not (model_path.exists() and class_names_path.exists()):
        return None
    from src.predict import PlantDiseasePredictor

    predictor = PlantDiseasePredictor(str(model_path), str(class_names_path))
    if predictor.is_tflite:
        num_outputs = int(predictor._tflite_output["shape"][-1])
    else:
        num_outputs = int(predictor.model.output_shape[-1])
    if num_outputs != len(predictor.class_names):
        raise ValueError(
            f"model has {num_outputs} outputs but class_names.json lists {len(predictor.class_names)} classes"
        )
    return predictor


def _discover_samples() -> list[Path]:
    """Lists the real held-out leaf photos shipped in app/samples/."""
    samples_dir = PROJECT_ROOT / "app" / "samples"
    if not samples_dir.is_dir():
        return []
    return sorted(
        p for p in samples_dir.glob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )


def _render_trial_accuracy(file_id: str, predicted: str, class_names: list[str]) -> None:
    """Lets the user mark the correct class of an upload and shows the accuracy over their own trials."""
    trials = st.session_state.setdefault("trials", {})
    truth = st.selectbox(
        "Correct class (optional, to measure accuracy on your own photos)",
        options=[""] + class_names,
        format_func=lambda c: " - ".join(parse_class_label(c)) if c else "Not known",
        key=f"truth_{file_id}",
    )
    if truth:
        trials[file_id] = truth == predicted
        (st.success if trials[file_id] else st.error)("Correct" if trials[file_id] else "Wrong")
    else:
        trials.pop(file_id, None)
    model = file_id.rsplit("|", 1)[0]
    marked = [ok for key, ok in trials.items() if key.rsplit("|", 1)[0] == model]  # this model only
    if marked:
        st.metric("Accuracy on your photos", f"{sum(marked) / len(marked):.1%}", f"{sum(marked)} of {len(marked)} correct",
                  delta_color="off")


def main() -> None:
    """Launches the Streamlit leaf screening, evaluation, and bonus dashboard."""
    st.markdown('<div class="main-header">🌿 PlantVillage Leaf Disease Classifier</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Deep Learning-Powered Agronomic Screening across 38 Plant Conditions</div>',
        unsafe_allow_html=True,
    )

    available_models = _discover_models()
    default_model = PROJECT_ROOT / "models" / "plant_disease_model.keras"
    remote_url = _resolve_remote_model_url()
    if not available_models and remote_url:
        try:
            with st.spinner("Downloading released model checkpoint for cloud demo..."):
                suffix = ".tflite" if remote_url.lower().endswith(".tflite") else ".keras"
                dest = PROJECT_ROOT / "models" / (
                    "plant_disease_model" + suffix
                )
                _download_remote_model(remote_url, dest)
                available_models = _discover_models()
        except Exception as exc:
            st.warning(f"Could not fetch released model from configured URL ({exc}).")

    model_options = [str(p) for p in available_models] if available_models else [str(default_model)]

    st.sidebar.title("ℹ️ Project Info")
    selected_model = st.sidebar.selectbox(
        "Model Checkpoint",
        options=model_options,
        format_func=lambda p: str(Path(p).relative_to(PROJECT_ROOT)) if Path(p).is_relative_to(PROJECT_ROOT) else p,
    )
    load_error = None
    try:
        with st.spinner("Loading the model..."):
            predictor = load_predictor(selected_model)
    except Exception as exc:
        predictor, load_error = None, exc

    st.sidebar.markdown(f"**Engine Status:** `{'Trained Model' if predictor else 'No trained model found'}`")
    st.sidebar.markdown("**Course:** AIE231 Neural Networks")
    st.sidebar.markdown("**Demo Owner:** Mohamed Yasser Mohamed (24100631)")
    st.sidebar.markdown("**Tech Lead:** Omar Hany Adel (24100597)")
    with st.sidebar.expander("👥 Full Team Ownership"):
        st.markdown(
            "- **1. Tech Lead:** Omar Hany Adel (`24100597`)\n"
            "- **2. Data Engineer:** Adham Mohamed Waheed (`24100500`)\n"
            "- **3. Baseline & Analysis:** Khaled Mohamed Ahmed (`24100541`)\n"
            "- **4. Model Architect:** Nouran Reda Moustafa (`24100658`)\n"
            "- **5. Experimentation:** Shahd Emad Eldeen Mossad (`24100568`)\n"
            "- **6. Evaluation & Deployment:** Mohamed Yasser Mohamed (`24100631`)"
        )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "### Supported Crops\n"
        "- Apple, Blueberry, Cherry\n"
        "- Corn (Maize), Grape, Orange\n"
        "- Peach, Bell Pepper, Potato\n"
        "- Raspberry, Soybean, Squash\n"
        "- Strawberry, Tomato"
    )
    st.sidebar.markdown("---")
    top_k_sel = st.sidebar.slider("Top Predictions to Show", min_value=3, max_value=10, value=5)

    tflite_models = [p for p in available_models if p.suffix.lower() == ".tflite"]
    compare_tflite_path = None
    if predictor and not predictor.is_tflite and tflite_models:
        if st.sidebar.checkbox("⚡ Compare with TFLite Variant", value=False):
            compare_tflite_path = st.sidebar.selectbox(
                "TFLite Variant",
                options=[str(p) for p in tflite_models],
                format_func=lambda p: Path(p).name,
            )

    tab_screen, tab_eval, tab_bonus = st.tabs([
        "🌿 Live Leaf Screening",
        "📊 Evaluation & Error Analysis",
        "🚀 Bonus Tracks (TFLite, PlantDoc & CI)",
    ])

    with tab_screen:
        if load_error is not None:
            st.error(f"Could not load `{Path(selected_model).name}`: {load_error}")
        elif predictor is None:
            st.error(
                "No trained model found in `models/`. Train one with "
                "`python -m src.train --config configs/model_c_finetune.yaml` "
                "or set `output.final_model_url` / `PLANTVILLAGE_MODEL_URL` for cloud deployment."
            )

        col1, col2 = st.columns([1, 1.2])
        active_image = None
        selected_failure_meta = None
        upload_id = None

        with col1:
            st.subheader("1. Select or Upload Leaf Image")
            failure_cases = _discover_failure_cases()
            samples = _discover_samples()
            source_options = ["Upload Leaf Photo"]
            if samples:
                source_options.append("Use Sample Leaf (Held-Out Test)")
            if failure_cases:
                source_options.append("Inspect Real Failure Case (Held-Out Test)")
            input_mode = st.radio("Input Source", options=source_options, horizontal=False)

            if input_mode == "Upload Leaf Photo":
                uploaded_file = st.file_uploader("Select an RGB leaf photo (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
                if uploaded_file is not None:
                    active_image = _open_image(uploaded_file)
                    if active_image is not None:
                        upload_id = f"{selected_model}|{uploaded_file.file_id}"
                        st.image(active_image, caption="Uploaded Leaf Specimen", use_container_width=True)
                else:
                    st.info("👆 Upload an unseen leaf image (.jpg, .jpeg, .png) to run inference.")
            elif input_mode == "Inspect Real Failure Case (Held-Out Test)":
                idx = st.selectbox(
                    "Choose Misclassified Test Sample",
                    options=list(range(len(failure_cases))),
                    format_func=lambda i: (
                        f"[{failure_cases[i]['model_tag']}] True: {failure_cases[i]['true_class']} "
                        f"-> Pred: {failure_cases[i]['predicted_class']}"
                    ),
                )
                selected_failure_meta = failure_cases[idx]
                active_image = Image.open(selected_failure_meta["filepath"])
                st.image(
                    active_image,
                    caption=f"Ground Truth: {selected_failure_meta['true_class']}",
                    use_container_width=True,
                )
                reason_text = selected_failure_meta.get("failure_reason", "")
                extra_reason = f"\n\n**Failure Reason:** {reason_text}" if reason_text and reason_text != "nan" else ""
                st.error(
                    f"**Documented Failure Category:** `{selected_failure_meta['failure_category']}`\n\n"
                    f"**True Class:** `{selected_failure_meta['true_class']}`"
                    f"{extra_reason}"
                )
            else:
                sample_path = st.selectbox(
                    "Choose a real test leaf",
                    options=samples,
                    format_func=lambda p: p.stem.rsplit("__", 1)[0],
                )
                active_image = Image.open(sample_path)
                st.image(active_image, caption=f"Ground truth: {sample_path.stem.rsplit('__', 1)[0]}", use_container_width=True)

        with col2:
            st.subheader("2. Disease Diagnosis & Screening")
            if active_image is not None and predictor is not None:
                with st.spinner("Analyzing leaf pathology through neural network..."):
                    results = predictor.predict(active_image, top_k=top_k_sel)

                if selected_failure_meta is not None:
                    is_wrong = results["predicted_class"] != selected_failure_meta["true_class"]
                    if is_wrong:
                        st.warning(
                            f"Failure Confirmed: Predicted `{results['predicted_class']}` "
                            f"instead of ground truth `{selected_failure_meta['true_class']}`."
                        )
                    else:
                        st.info(
                            f"Current checkpoint `{Path(selected_model).name}` correctly recovered "
                            f"`{selected_failure_meta['true_class']}` on this earlier failure sample."
                        )

                crop, condition = parse_class_label(results["predicted_class"])
                is_healthy = results["is_healthy"]

                st.markdown(f"### **{crop}** — *{condition}*")
                if is_healthy:
                    st.markdown('<span class="healthy-badge">✔ HEALTHY SPECIMEN</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="diseased-badge">⚠️ DISEASE DETECTED</span>', unsafe_allow_html=True)

                if results["confidence"] < LOW_CONFIDENCE_THRESHOLD:
                    st.warning(
                        f"Low confidence ({results['confidence']:.0%}). Treat this as uncertain: check the other "
                        "candidates below, or retake the photo with one leaf on a plain background."
                    )

                st.write("")
                col_m1, col_m2, col_m3 = st.columns(3)
                col_m1.metric("Confidence", f"{results['confidence']:.2%}")
                col_m2.metric("Latency", f"{results['inference_time_ms']} ms")
                col_m3.metric("Model Footprint", f"{results['model_size_mb']} MB")

                if upload_id:
                    _render_trial_accuracy(upload_id, results["predicted_class"], predictor.class_names)

                if compare_tflite_path:
                    lite_predictor = load_predictor(compare_tflite_path)
                    if lite_predictor is not None:
                        lite_res = lite_predictor.predict(active_image, top_k=top_k_sel)
                        speedup = results["inference_time_ms"] / max(lite_res["inference_time_ms"], 0.01)
                        size_save = (1.0 - lite_res["model_size_mb"] / max(results["model_size_mb"], 0.01)) * 100.0
                        with st.expander("⚡ TFLite Quantized Comparison", expanded=True):
                            lc1, lc2, lc3 = st.columns(3)
                            lc1.metric("TFLite Diagnosis", lite_res["predicted_class"].split("___")[-1].replace("_", " "))
                            lc2.metric("TFLite Latency", f"{lite_res['inference_time_ms']} ms", f"{speedup:.2f}x speedup")
                            lc3.metric("TFLite Footprint", f"{lite_res['model_size_mb']} MB", f"-{size_save:.1f}% size")

                st.markdown("---")
                st.markdown("#### **Top Prediction Probabilities**")
                for item in results["top_k"]:
                    c_crop, c_cond = parse_class_label(item["class_name"])
                    label_display = f"{c_crop} - {c_cond}"
                    prob = item["confidence"]
                    st.write(f"**{label_display}**: `{prob:.2%}`")
                    st.progress(min(max(float(prob), 0.0), 1.0))

                st.markdown("---")
                st.markdown("#### **Agronomist Recommendation**")
                if is_healthy:
                    st.success(
                        "No pathogen markers identified. Maintain standard hydration, sunlight exposure, "
                        "and periodic field monitoring."
                    )
                else:
                    st.warning(
                        f"Inspection advised for **{condition}** on **{crop}**. Isolate affected foliage "
                        "and consult certified agricultural extension guidelines (this tool is an educational "
                        "screening prototype, not an official agronomic certification)."
                    )
            else:
                st.write("Awaiting image input...")

    with tab_eval:
        _render_evaluation_tab()

    with tab_bonus:
        _render_bonus_tab()


if __name__ == "__main__":
    main()
