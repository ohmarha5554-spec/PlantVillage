# PlantVillage Dataset Guide
**Owner:** Adham Mohamed Waheed (`24100500`) — *Role 2: Data Engineer*

## Overview
- **Dataset**: PlantVillage
- **Task**: 38-class plant disease classification from RGB leaf images
- **Total Images**: ~54,303 images
- **Classes**: 38 classes spanning 14 crop species (Apple, Blueberry, Cherry, Corn, Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, Tomato)
- **License**: CC BY-SA 3.0 (authors' dataset card)
- **Reference**: Hughes, D., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv:1511.08060*.

## Storage Guidelines
> **IMPORTANT**: In accordance with project requirements and Git best practices, **do NOT commit raw image folders to git**.
> `data/raw/` and `data/processed/` are explicitly added to `.gitignore`.

## Where the code looks for the images
`src.utils.config.resolve_raw_dir` is the one place that decides this. In order:
1. the `PLANTVILLAGE_DATA_DIR` environment variable;
2. `data/raw/plantvillage/` in the repository;
3. `~/PlantVillage_data/raw/plantvillage/` (useful when the repository is inside OneDrive).

## Download Methods

### Option 1: Authors' repository (default)
Needs only `git`; downloads the 38 colour class folders and `leaf-map.json`:
```bash
python data/download_data.py
```
`leaf-map.json` tells which photos show the same physical leaf. `src/data.py` uses it to keep
all photos of one leaf in the same split.

### Option 2: Kaggle mirror
```bash
python data/download_data.py --source kaggle
```
This uses `abdallahalidev/plantvillage-dataset` (38 classes) and has no leaf map.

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
