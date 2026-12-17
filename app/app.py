"""
app/app.py
Owner: Mohamed Yasser Mohamed (24100631) — Role 6: Evaluation & Deployment Engineer
Work Package: Live interactive Streamlit demo application built on top of src.predict.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.download_data import PLANT_VILLAGE_CLASSES

st.set_page_config(
    page_title="PlantVillage Leaf Disease Classifier",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        color: #2E7D32;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555;
        margin-bottom: 1.5rem;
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
    return sorted(set(found))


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
        for _, row in df.head(10).iterrows():
            img_path = Path(str(row["filepath"]))
            if not img_path.is_absolute():
                img_path = PROJECT_ROOT / img_path
            if img_path.is_file():
                cases.append({
                    "model_tag": model_tag,
                    "filepath": img_path,
                    "true_class": str(row.get("true_class", "Unknown")),
                    "predicted_class": str(row.get("predicted_class", "Unknown")),
                    "failure_category": str(row.get("failure_category", "Unknown")),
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
    c1.metric("Macro-F1", _fmt_metric(metrics_data.get("macro_f1")))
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

    cls_report_csv = model_eval_dir / "classification_report.csv"
    if cls_report_csv.is_file():
        rep_df = pd.read_csv(cls_report_csv)
        first_col = rep_df.columns[0]
        class_rows = rep_df[~rep_df[first_col].astype(str).isin(["accuracy", "macro avg", "weighted avg"])].copy()
        if "f1-score" in class_rows.columns and not class_rows.empty:
            st.markdown("#### Lowest Per-Class F1-Score Classes")
            st.dataframe(class_rows.sort_values("f1-score", ascending=True).head(8), use_container_width=True)

    opt_csv = PROJECT_ROOT / "experiments" / "optimization_benchmark.csv"
    opt_png = PROJECT_ROOT / "experiments" / "curves" / "optimization_size_speed.png"
    if opt_csv.is_file():
        st.markdown("---")
        st.subheader("Model-Size & Speed Optimization Benchmark (TFLite)")
        st.dataframe(pd.read_csv(opt_csv), use_container_width=True)
        if opt_png.is_file():
            st.image(str(opt_png), caption="Keras FP32 vs. TFLite FP32 / Float16 / INT8 Footprint & Latency", use_container_width=True)

    ext_summary = PROJECT_ROOT / "experiments" / "external_evaluation" / "domain_shift_summary.csv"
    if ext_summary.is_file():
        st.markdown("---")
        st.subheader("Cross-Domain Generalization (Second Dataset — PlantDoc)")
        st.dataframe(pd.read_csv(ext_summary), use_container_width=True)


@st.cache_resource
def load_predictor(model_path_str: str):
    """Loads PlantDiseasePredictor for a trained model, or falls back to demo mode."""
    model_path = Path(model_path_str)
    class_names_path = PROJECT_ROOT / "models" / "class_names.json"

    if model_path.exists() and class_names_path.exists():
        try:
            from src.predict import PlantDiseasePredictor
            return PlantDiseasePredictor(str(model_path), str(class_names_path)), "Trained Model"
        except Exception as exc:
            st.warning(f"Could not load trained model ({exc}). Falling back to demonstration mode.")

    class MockPredictor:
        """Synthetic fallback when no trained .keras weights exist locally."""

        def __init__(self):
            self.class_names = PLANT_VILLAGE_CLASSES

        def predict(self, image_input, top_k=5):
            """Produces deterministic synthetic top-k predictions for demo fallback mode."""
            start = time.perf_counter()
            arr = np.asarray(image_input.convert("RGB").resize((64, 64)), dtype=np.int64)
            seed = int(arr.sum()) % (2**31)
            rng = np.random.default_rng(seed)

            top_idx = int(rng.choice([0, 1, 3, 11, 20, 21, 22, 29, 30, 37]))
            top_cls = self.class_names[top_idx]
            conf = float(rng.uniform(0.84, 0.96))

            others = [i for i in range(len(self.class_names)) if i != top_idx]
            rng.shuffle(others)
            rem_probs = rng.dirichlet(np.ones(top_k - 1)) * (1.0 - conf)

            top_k_preds = [{"class_index": top_idx, "class_name": top_cls, "confidence": conf}]
            for idx, prob in zip(others[:top_k - 1], rem_probs):
                top_k_preds.append({
                    "class_index": idx,
                    "class_name": self.class_names[idx],
                    "confidence": float(prob),
                })

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return {
                "predicted_class": top_cls,
                "confidence": conf,
                "is_healthy": "healthy" in top_cls.lower(),
                "inference_time_ms": round(elapsed_ms, 2),
                "model_size_mb": 0.0,
                "top_k": top_k_preds,
            }

    return MockPredictor(), "Demonstration Mode (No Trained .keras Checkpoint Found)"


def main() -> None:
    """Launches the Streamlit leaf screening and evaluation dashboard."""
    st.markdown('<div class="main-header">🌿 PlantVillage Leaf Disease Classifier</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Deep Learning-Powered Agronomic Screening across 38 Plant Conditions</div>',
        unsafe_allow_html=True,
    )

    available_models = _discover_models()
    default_model = PROJECT_ROOT / "models" / "plant_disease_model.keras"
    model_options = [str(p) for p in available_models] if available_models else [str(default_model)]

    st.sidebar.title("ℹ️ Project Info")
    selected_model = st.sidebar.selectbox(
        "Model Checkpoint",
        options=model_options,
        format_func=lambda p: str(Path(p).relative_to(PROJECT_ROOT)) if Path(p).is_relative_to(PROJECT_ROOT) else p,
    )
    predictor, mode_status = load_predictor(selected_model)

    st.sidebar.markdown(f"**Engine Status:** `{mode_status}`")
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

    tab_screen, tab_eval = st.tabs(["🌿 Live Leaf Screening", "📊 Model Evaluation & Error Analysis"])

    with tab_screen:
        if mode_status != "Trained Model":
            st.warning(
                "Running in **Demonstration Mode** because no trained `.keras` checkpoint was found in `models/`. "
                "Train a model via `python -m src.train --config configs/model_c_finetune.yaml` to run real neural inference."
            )

        col1, col2 = st.columns([1, 1.2])
        active_image = None
        selected_failure_meta = None

        with col1:
            st.subheader("1. Select or Upload Leaf Image")
            failure_cases = _discover_failure_cases()
            source_options = ["Upload Leaf Photo", "Use Sample Leaf Specimen"]
            if failure_cases:
                source_options.append("Inspect Real Failure Case (Held-Out Test)")
            input_mode = st.radio("Input Source", options=source_options, horizontal=False)

            if input_mode == "Upload Leaf Photo":
                uploaded_file = st.file_uploader("Select an RGB leaf photo (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
                if uploaded_file is not None:
                    active_image = Image.open(uploaded_file)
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
                st.error(
                    f"**Documented Failure Category:** `{selected_failure_meta['failure_category']}`\n\n"
                    f"**True Class:** `{selected_failure_meta['true_class']}`"
                )
            else:
                sample_arr = np.zeros((224, 224, 3), dtype=np.uint8)
                sample_arr[:, :, 1] = 160
                sample_arr[50:120, 50:120, 0] = 180
                active_image = Image.fromarray(sample_arr)
                st.image(active_image, caption="Generated Synthetic Sample Leaf", use_container_width=True)
                st.caption(
                    "Tip: Switch to 'Inspect Real Failure Case' after running evaluation on Colab "
                    "to demonstrate a real held-out test failure case alongside live unseen predictions."
                )

        with col2:
            st.subheader("2. Disease Diagnosis & Screening")
            if active_image is not None:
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

                st.write("")
                col_m1, col_m2, col_m3 = st.columns(3)
                col_m1.metric("Confidence", f"{results['confidence']:.2%}")
                col_m2.metric("Latency", f"{results['inference_time_ms']} ms")
                col_m3.metric("Model Footprint", f"{results['model_size_mb']} MB")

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


if __name__ == "__main__":
    main()
