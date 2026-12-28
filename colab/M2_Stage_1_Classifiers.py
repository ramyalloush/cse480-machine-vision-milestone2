# ==============================================================================
# Milestone 2 — Colab Stage 1: Task 1 (Fine-Tune 3 Classifiers)
# Models: ResNet-50, Swin-Tiny, ConvNeXt-Tiny (4 fair trials each <= 8)
# Outputs: results/tables/table_2_1_classifiers.csv + confusion matrices + best ckpts
# Resumable: safe to re-run if Colab disconnects.
# ==============================================================================

import os
os.chdir("/content/drive/MyDrive/cse480_mv_project")

# Run in Colab cell:
# !python -m src.m2_classifiers --data-dir /content/data --splits-path features/splits.json --batch-size 32 --max-epochs 15 --patience 4 --seed 42
