"""
Supporting modules used by the five core files in src/ (data, models, train, evaluate, predict).

config       project paths, YAML config loading, team ownership
baselines    fits and scores the majority-class and logistic-regression baselines
experiments  tuning and ablation studies (one YAML file per run in configs/)
hand_counts  hand parameter counts for the pretrained backbones
optimize     TFLite size and latency benchmark (bonus)
reproduce    reproduces the final test metrics with one command
"""
