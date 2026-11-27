# Project Reports and Presentation Materials

This folder contains final deliverable documentation for the AIE231 project:
- **Final Report PDF**: In-depth academic report covering problem formulation, dataset exploration, baseline analysis, neural architectures, ablation studies, and deployment.
- **Presentation Slides**: Slide deck summarizing motivation, technical methodology, experimental results, and demo walkthrough.

## Report Outline
1. **Introduction & Agricultural Context**: Economic impact of crop diseases, target users (farmers, agronomists), and cost of false negatives vs false positives.
2. **Dataset & Preprocessing**: 38 classes, 54,303 images, handling severe class imbalance, perceptual hash deduplication to eliminate data leakage.
3. **Model Architectures**:
   - Majority & Logistic Regression baselines
   - Custom CNN (Model A) with hand-computed parameter verification
   - Pretrained ResNet-50 (Model B: frozen base; Model C: fine-tuned)
4. **Experimental Results & Ablation Studies**:
   - Learning rate, batch size, optimizer comparisons
   - Ablations: with/without augmentation, with/without class weights, with/without dropout, frozen vs fine-tuned
   - Multi-seed validation (mean ± std across seeds 42, 123, 999)
5. **Evaluation & Error Analysis**:
   - Macro-F1 score, precision-recall tradeoffs
   - Detailed inspection of 20+ misclassified images and visual confusion patterns
6. **Inference & Web Demo**:
   - Streamlit application walkthrough, latency benchmarks, model size.
