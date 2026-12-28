# ==============================================================================
# Milestone 2 — Colab Stage 3: Task 2 (Semantic Segmentation — U-Net ResNet-34)
# 256x256 images & nearest-neighbour masks, 3 trimap classes (pet, background, border)
# Outputs: results/tables/table_2_2_semantic_seg.csv
#          results/figures/fig_m2_semantic_predictions.png
#          results/m2_history/semantic_test_pet_masks.npz (for Task 3 comparison)
# Resumable: safe to re-run if Colab disconnects.
# ==============================================================================

import os
os.chdir("/content/drive/MyDrive/cse480_mv_project")

# Run in Colab cell:
# !python -m src.m2_semantic_seg --data-dir /content/data --splits-path features/splits.json --batch-size 16 --seed 42
