# CSE480: Machine Vision — Oxford-IIIT Pet Classification & Segmentation (Milestone 2)

**Ain Shams University — Faculty of Engineering (ICHEP)**  
**Mechatronics & Automation Program | Fall 2026**  
**Instructors:** Prof. Hossam Hassan & Eng. Mohamed Mohana  

**Team Members:**
- Ramy Ahmed Alloush (`22P0086`)
- Mohamed Hamdy (`21P0120`)
- Mohamed Almonady (`22P0203`)
- Seif Mostafa (`22P0261`)
- Marwan Ali (`22P0115`)

---

## Key Results (Locked Splits: 2,944 TRAIN / 736 VAL / 3,669 TEST, `SEED=42`)

| Task | Best Model | VAL Metric | TEST Metric | Inference |
| :--- | :--- | :---: | :---: | :---: |
| **Task 1: Classifiers** | ConvNeXt-Tiny *(Best TEST)* | 94.84% Acc | **93.16% Acc** (93.00% F1) | 5.42 ms/img |
| **Task 1b: HP Tuning** | ResNet-50 *(Trial 13, 20 trials / 7 HPs)* | **96.06% Acc** | **92.10% Acc** (91.96% F1) | 5.26 ms/img |
| **Task 2: Semantic Seg** | U-Net (ResNet-34, 256×256) | **81.36% mIoU** | **81.20% mIoU** (93.58% PixAcc) | 9.15 ms/img |
| **Task 3: Instance Seg** | Mask R-CNN (ResNet-50 FPN v2, pet only) | 78.61% Mask AP | **98.80% Box AP@50 / 77.72% Mask AP** | 146.75 ms/img |

---

## Repository Structure

```text
├── src/
│   ├── m2_datasets.py         # Leakage-free locked split loader & PyTorch datasets
│   ├── m2_classifiers.py      # Task 1: ResNet-50, Swin-Tiny, ConvNeXt-Tiny (AMP)
│   ├── m2_hp_tuning.py        # Task 1b: 20-trial random search over 7 HPs
│   ├── m2_semantic_seg.py     # Task 2: U-Net (ResNet-34) 3-class trimap segmentation
│   ├── m2_instance_seg.py     # Task 3: Mask R-CNN + head-to-head pet IoU comparison
│   └── m2_plots.py            # Master figure & cross-milestone Pareto generator
├── tests/
│   └── test_milestone2.py     # 10 offline CPU unit tests (pytest)
├── colab/                     # Resumable Google Colab T4 stage scripts (Stages 0–5)
├── notebooks/
│   └── milestone2_demo.ipynb  # Fast ~1–2 min notebook reproducing Table 2.1 on TEST
├── results/
│   ├── tables/                # Exact CSV tables (Tables 1.1–1.5 & Tables 2.1–2.4)
│   └── figures/               # High-DPI confusion matrices, curves, seg overlays & Pareto plot
└── report/
    └── Milestone_2_Official_Report.pdf
```

## Links & Artifacts
- **GitHub Repository:** https://github.com/ramyalloush/cse480-machine-vision-milestone2
- **Google Drive Project Folder (Locked Splits, Trained Checkpoints & Results):** https://drive.google.com/drive/folders/14UWq4_mq7BfEew9dEpfqGFThnr8sE3NL

## Quick Reproduction
Run unit tests:
```bash
pytest -v tests/test_milestone2.py
```
Run the fast demonstration notebook on Google Colab (T4 GPU): open `notebooks/milestone2_demo.ipynb`.
