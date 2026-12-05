# PlantVillage Dataset Guide
**Owner:** Adham Mohamed Waheed (`24100500`) — *Role 2: Data Engineer*

## Overview
- **Dataset**: PlantVillage
- **Task**: 38-class plant disease classification from RGB leaf images
- **Total Images**: ~54,303 images
- **Classes**: 38 classes spanning 14 crop species (Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato)
- **License**: Public Domain (CC0 1.0 Universal)
- **Reference**: Hughes, D., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv:1511.08060*.

## Storage Guidelines
> **IMPORTANT**: In accordance with project requirements and Git best practices, **do NOT commit raw image folders to git**.
> `data/raw/` and `data/processed/` are explicitly added to `.gitignore`.

## Download Methods

### Option 1: Using the automated download script
Run:
```bash
python data/download_data.py --source kaggle
```
or for generating a small local mock dataset for smoke testing the whole pipeline:
```bash
python data/download_data.py --source smoke-test
```

### Option 2: Kaggle CLI
```bash
kaggle datasets download -d emmarex/plantdisease -p data/raw/
unzip data/raw/plantdisease.zip -d data/raw/plantvillage/
```

### Option 3: TensorFlow Datasets (TFDS)
```python
import tensorflow_datasets as tfds
dataset, info = tfds.load('plant_village', with_info=True, as_supervised=True)
```

## Directory Structure
```
data/
├── README.md
├── download_data.py
├── raw/
│   └── plantvillage/
│       ├── Apple___Apple_scab/
│       ├── Apple___Black_rot/
│       ├── Apple___Cedar_apple_rust/
│       ├── Apple___healthy/
│       └── ... (38 classes in total)
└── processed/
    ├── train.csv
    ├── val.csv
    └── test.csv
```
