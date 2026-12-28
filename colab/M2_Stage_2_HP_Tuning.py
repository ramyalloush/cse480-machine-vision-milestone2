# ==============================================================================
# Milestone 2 — Colab Stage 2: Task 1b (Random Search HP Tuning on Best Classifier)
# Tunes 7 HPs (lr, weight_decay, batch_size, dropout, label_smoothing, aug_strength, num_frozen_stages)
# Default: 20 random trials (<= 30 allowed) on VAL, evaluates winner ONCE on TEST.
# Outputs: results/tables/table_2_4_hp_tuning.csv + checkpoints/m2_hp_tuned_best.pt
# Resumable: safe to re-run if Colab disconnects.
# ==============================================================================

import os
os.chdir("/content/drive/MyDrive/cse480_mv_project")

# Run in Colab cell (adjust --n-trials up to 30 if time permits):
# !python -m src.m2_hp_tuning --data-dir /content/data --splits-path features/splits.json --n-trials 20 --max-epochs 12 --patience 3 --seed 42
