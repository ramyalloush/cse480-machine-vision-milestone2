# ==============================================================================
# Milestone 2 — Colab Stage 4: Task 3 (Instance Segmentation — Mask R-CNN)
# COCO-pretrained Mask R-CNN ResNet-50 FPN v2, single class (1=pet, pet pixels only)
# Outputs: results/tables/table_2_3_instance_seg.csv
#          results/tables/m2_pet_iou_comparison.csv (Mask R-CNN vs U-Net on TEST)
#          results/figures/fig_m2_semantic_vs_instance.png
# Resumable: safe to re-run if Colab disconnects.
# ==============================================================================

import os
os.chdir("/content/drive/MyDrive/cse480_mv_project")

# Run in Colab cell:
# !python -m src.m2_instance_seg --data-dir /content/data --splits-path features/splits.json --batch-size 8 --seed 42
