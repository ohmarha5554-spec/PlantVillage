# Models Directory
**Owners:** Omar Hany Adel (`24100597` — Final model selection & checkpoints) & Mohamed Yasser Mohamed (`24100631` — Deployment artifacts)

This directory stores trained model artifacts, serialized checkpoints, and shared preprocessing objects.

## Files
- `class_names.json`: Ordered list of the 38 plant disease classes matching the model output logits (label encoding).
- `preprocessing_config.json`: Shared preprocessing metadata (image size `224x224`, RGB bilinear resizing, `[0, 1]` rescaling, ImageNet Caffe BGR means, split ratios, and seed).
- `plant_disease_model.keras`: Final saved production model checkpoint (now Model B, frozen ResNet-50, best of 3 seeds by `val_macro_f1`; replaced by Model C only if C is better on validation).
- `checkpoints/`: Intermediate training checkpoints per epoch (git-ignored).
- `studies/`: Checkpoints of tuning and ablation runs (git-ignored), kept apart so they never overwrite the final model or enter `--all-models` evaluation.
