# Models Directory

This directory stores trained model artifacts, serialized checkpoints, and preprocessing metadata.

## Files
- `class_names.json`: Ordered list of the 38 plant disease classes matching the model output logits.
- `plant_disease_model.keras`: Recommended production model checkpoint (Model C fine-tuned ResNet-50).
- `checkpoints/`: Intermediate training checkpoints per epoch (git-ignored).
