
AIE231 - MILESTONE 4
Student: Shahd Emad
Role: Experimentation Engineer
Project: Plant Disease Classification - PlantVillage

Work completed:
- Learning-rate experiments (3 values)
- Batch-size experiments (3 values)
- Optimizer comparison (SGD, SGD with Momentum, Adam)
- Architecture experiment (Dense units)
- Experiment tracking CSV
- Learning curves
- Four ablation comparisons
- Final model with 3 random seeds
- Validation Macro-F1 mean and standard deviation
- Held-out test evaluation
- Confusion matrix, classification report and ROC-AUC OVR
- Error analysis output
- Inference function

Dataset: PlantVillage color images, downloaded from Kaggle (abdallahalidev/plantvillage-dataset)
Number of classes: 38
Class names: ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy', 'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy']

Important:
Hyperparameter tuning and ablation runs used a stratified 20% of the training split
and 30% of the validation split. The final 3-seed model used the full splits.
The uploaded Milestone 3 ZIP is preserved under Reference_Milestone3.
It contains Online Retail II product-analysis work and is not used as PlantVillage model input.

Run:
1. Open this notebook in Google Colab.
2. Run cells from top to bottom.
3. Connect Google Drive when prompted.
4. Use a GPU runtime; PlantVillage is downloaded with kagglehub.
5. Review experiment_tracking.csv and the saved plots.
6. The final project ZIP is created in the last cell.
