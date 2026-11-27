"""
app/app.py
Interactive Streamlit web demonstration for PlantVillage Disease Classification.
Provides real-time leaf image diagnosis, confidence metrics, and agricultural recommendations.
"""

import os
import sys
import json
import time
from pathlib import Path
from PIL import Image
import numpy as np
import streamlit as st

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.download_data import PLANT_VILLAGE_CLASSES

# Streamlit Page Configuration
st.set_page_config(
    page_title="PlantVillage Leaf Disease Classifier",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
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
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        border-left: 5px solid #2E7D32;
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


@st.cache_resource
def load_predictor():
    """Loads inference predictor or falls back to synthetic mock for immediate UI testing."""
    model_path = PROJECT_ROOT / "models" / "plant_disease_model.keras"
    class_names_path = PROJECT_ROOT / "models" / "class_names.json"

    if model_path.exists() and class_names_path.exists():
        try:
            from src.predict import PlantDiseasePredictor
            return PlantDiseasePredictor(str(model_path), str(class_names_path)), "Trained Model"
        except Exception as e:
            st.warning(f"Could not load trained model ({e}). Using demonstration predictor mode.")

    # Demonstration mode
    class MockPredictor:
        def __init__(self):
            self.class_names = PLANT_VILLAGE_CLASSES

        def predict(self, image_input, top_k=5):
            time.sleep(0.12)  # simulate inference
            np.random.seed(int(time.time() * 1000) % 2**32)
            # Pick a realistic sample prediction
            top_idx = np.random.choice([0, 1, 3, 11, 20, 21, 22, 29, 30, 37])
            top_cls = self.class_names[top_idx]
            conf = float(np.random.uniform(0.88, 0.99))

            other_indices = [i for i in range(len(self.class_names)) if i != top_idx]
            np.random.shuffle(other_indices)

            rem_probs = np.random.dirichlet(np.ones(top_k - 1)) * (1.0 - conf)

            top_k_preds = [{"class_index": top_idx, "class_name": top_cls, "confidence": conf}]
            for idx, p in zip(other_indices[:top_k - 1], rem_probs):
                top_k_preds.append({"class_index": idx, "class_name": self.class_names[idx], "confidence": float(p)})

            return {
                "predicted_class": top_cls,
                "confidence": conf,
                "is_healthy": "healthy" in top_cls.lower(),
                "inference_time_ms": 118.5,
                "model_size_mb": 94.2,
                "top_k": top_k_preds
            }

    return MockPredictor(), "Demonstration Mode"


def main():
    st.markdown('<div class="main-header">🌿 PlantVillage Leaf Disease Classifier</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Deep Learning-Powered Agronomic Screening across 38 Plant Conditions</div>', unsafe_allow_html=True)

    predictor, mode_status = load_predictor()

    # Sidebar
    st.sidebar.title("ℹ️ Project Info")
    st.sidebar.markdown(f"**Engine Status:** `{mode_status}`")
    st.sidebar.markdown("**Course:** AIE231 Deep Learning")
    st.sidebar.markdown("**Team:** Tech Lead Omar Hany Adel & Team")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Supported Crops")
    st.sidebar.markdown("- Apple, Blueberry, Cherry\n- Corn (Maize), Grape, Orange\n- Peach, Bell Pepper, Potato\n- Raspberry, Soybean, Squash\n- Strawberry, Tomato")
    st.sidebar.markdown("---")
    top_k_sel = st.sidebar.slider("Top Predictions to Show", min_value=3, max_value=10, value=5)

    # Main UI
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.subheader("1. Upload Leaf Image")
        uploaded_file = st.file_uploader("Select an RGB leaf photo (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Leaf Specimen", use_column_width=True)
        else:
            st.info("👆 Upload an image or select a sample image below to begin analysis.")
            if st.button("Use Sample Leaf Image"):
                # Generate sample leaf pattern for test
                sample_arr = np.zeros((224, 224, 3), dtype=np.uint8)
                sample_arr[:, :, 1] = 160
                sample_arr[50:120, 50:120, 0] = 180  # simulated spot
                image = Image.fromarray(sample_arr)
                st.image(image, caption="Generated Sample Leaf", use_column_width=True)
                uploaded_file = "sample"

    with col2:
        st.subheader("2. Diagnostic Diagnosis & Screening")
        if uploaded_file is not None:
            with st.spinner("Analyzing leaf pathology through neural network..."):
                results = predictor.predict(image, top_k=top_k_sel)

            crop, condition = parse_class_label(results["predicted_class"])
            is_healthy = results["is_healthy"]

            # Diagnosis Header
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
                st.progress(float(prob))

            st.markdown("---")
            st.markdown("#### **Agronomist Recommendation**")
            if is_healthy:
                st.success("No pathogen markers identified. Maintain standard hydration, sunlight exposure, and regular monitoring.")
            else:
                st.warning(f"Immediate inspection advised for **{condition}** on **{crop}**. Consider isolating affected plants to prevent spread and consult certified agricultural extension guidelines.")
        else:
            st.write("Awaiting image input...")


if __name__ == "__main__":
    main()
