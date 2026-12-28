"""
Milestone 2 Master Figure Generator.

Generates all required high-DPI figures for the Milestone 2 report:
  1. Training & validation curves for EVERY model (`fig_m2_1_training_curves.png`).
  2. VAL accuracy against each of the 7 tuned hyper-parameters (`fig_m2_2_hp_vs_val_accuracy.png`).
  3. Accuracy vs. Cost Pareto plot covering EVERY configuration of BOTH Milestone 1 and Milestone 2
     (`fig_m2_5_accuracy_vs_cost_both_milestones.png`).
  (Confusion matrices & segmentation GT/prediction comparisons are generated directly during evaluation.)
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _load_json_if_exists(path: str):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    return None


def plot_all_training_curves(save_path: str = "results/figures/fig_m2_1_training_curves.png") -> None:
    """Plot training & validation curves for all 6 Milestone 2 models in a 2x3 grid."""
    panels = [
        ("ResNet-50 (Classifier)", "results/m2_history/cls_resnet50_best_history.json", "cls"),
        ("Swin-Tiny (Classifier)", "results/m2_history/cls_swin_tiny_best_history.json", "cls"),
        ("ConvNeXt-Tiny (Classifier)", "results/m2_history/cls_convnext_tiny_best_history.json", "cls"),
        ("HP-Tuned Best Classifier", "results/m2_history/hp_tuned_best_history.json", "cls"),
        ("U-Net ResNet-34 (Semantic Seg)", "results/m2_history/semseg_best_history.json", "semseg"),
        ("Mask R-CNN (Instance Seg)", "results/m2_history/maskrcnn_best_history.json", "instseg"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2))
    for ax, (title, path, kind) in zip(axes.ravel(), panels):
        hist = _load_json_if_exists(path)
        if hist is None:
            ax.text(0.5, 0.5, f"Missing:\n{os.path.basename(path)}", ha="center", va="center", fontsize=10, color="gray")
            ax.set_title(title, fontweight="bold")
            ax.axis("off")
            continue

        epochs = np.arange(1, len(hist["train_loss"]) + 1)
        ax2 = ax.twinx()

        l1 = ax.plot(epochs, hist["train_loss"], "o-", color="#1f77b4", label="Train Loss", linewidth=2, markersize=4)
        lines = list(l1)

        if kind == "cls":
            lines += ax.plot(epochs, hist["val_loss"], "s--", color="#ff7f0e", label="Val Loss", linewidth=2, markersize=4)
            lines += ax2.plot(epochs, [v * 100.0 for v in hist["val_acc"]], "^-", color="#2ca02c", label="Val Acc (%)", linewidth=2, markersize=4)
            ax2.set_ylabel("VAL Accuracy (%)", color="#2ca02c")
        elif kind == "semseg":
            lines += ax.plot(epochs, hist["val_loss"], "s--", color="#ff7f0e", label="Val Loss", linewidth=2, markersize=4)
            lines += ax2.plot(epochs, [v * 100.0 for v in hist["val_mean_iou"]], "^-", color="#2ca02c", label="Val mIoU (%)", linewidth=2, markersize=4)
            ax2.set_ylabel("VAL Mean IoU (%)", color="#2ca02c")
        elif kind == "instseg":
            lines += ax2.plot(epochs, [v * 100.0 for v in hist["val_mask_ap50_95"]], "^-", color="#2ca02c", label="Val Mask AP", linewidth=2, markersize=4)
            lines += ax2.plot(epochs, [v * 100.0 for v in hist["val_box_ap50"]], "d--", color="#d62728", label="Val Box AP@50", linewidth=1.8, markersize=4)
            ax2.set_ylabel("VAL AP (%)", color="#2ca02c")

        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss", color="#1f77b4")
        ax.grid(True, linestyle=":", alpha=0.6)

        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc="best", fontsize=8)

    plt.suptitle("Milestone 2: Training and Validation Curves for All Models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


def plot_hp_vs_val_accuracy(
    csv_path: str = "results/tables/table_2_4_hp_tuning.csv",
    save_path: str = "results/figures/fig_m2_2_hp_vs_val_accuracy.png",
) -> None:
    """Plot VAL accuracy against each of the 7 tuned hyper-parameters."""
    if not os.path.exists(csv_path):
        print(f"Skipping HP plot: '{csv_path}' not found.")
        return

    df = pd.read_csv(csv_path)
    best_idx = int(df["val_accuracy"].idxmax())
    val_pct = df["val_accuracy"] * 100.0

    hps = [
        ("learning_rate", "Learning Rate (log scale)", True, False),
        ("weight_decay", "Weight Decay (log scale)", True, False),
        ("batch_size", "Batch Size", False, False),
        ("dropout", "Dropout Rate", False, False),
        ("label_smoothing", "Label Smoothing", False, False),
        ("aug_strength", "Augmentation Strength", False, True),
        ("num_frozen_stages", "Frozen Backbone Stages", False, False),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2))
    axes_flat = axes.ravel()

    for idx, (col, label, is_log, is_cat) in enumerate(hps):
        ax = axes_flat[idx]
        if is_cat:
            cats = ["light", "medium", "strong"]
            x_map = {c: i for i, c in enumerate(cats)}
            xs = [x_map.get(str(v), 0) for v in df[col]]
            ax.scatter(xs, val_pct, s=55, alpha=0.8, color="#1f77b4", edgecolors="black", linewidth=0.5)
            ax.scatter([xs[best_idx]], [val_pct.iloc[best_idx]], s=150, marker="*", color="#e74c3c", zorder=5, label="Chosen Best")
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels(cats)
        else:
            xs = df[col].astype(float)
            ax.scatter(xs, val_pct, s=55, alpha=0.8, color="#1f77b4", edgecolors="black", linewidth=0.5)
            ax.scatter([xs.iloc[best_idx]], [val_pct.iloc[best_idx]], s=150, marker="*", color="#e74c3c", zorder=5, label="Chosen Best")
            if is_log:
                ax.set_xscale("log")

        ax.set_title(label, fontweight="bold", fontsize=10.5)
        ax.set_ylabel("VAL Accuracy (%)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8, loc="lower right")

    # Summary panel in slot 7
    ax_sum = axes_flat[7]
    ax_sum.plot(df["trial_id"], val_pct, "o-", color="#34495e", alpha=0.75, label="Trial VAL Acc")
    ax_sum.plot(df["trial_id"], val_pct.cummax(), "-", color="#e74c3c", linewidth=2.2, label="Running Best")
    ax_sum.set_title("Random Search Progress", fontweight="bold", fontsize=10.5)
    ax_sum.set_xlabel("Trial #")
    ax_sum.set_ylabel("VAL Accuracy (%)")
    ax_sum.grid(True, linestyle=":", alpha=0.6)
    ax_sum.legend(fontsize=8)

    model_name = str(df["model"].iloc[0]) if "model" in df.columns else "Best Classifier"
    plt.suptitle(f"Hyper-Parameter Random Search ({model_name}, {len(df)} Trials): VAL Accuracy vs. Each Hyper-Parameter", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")


def _pareto_frontier(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Return boolean mask of Pareto-optimal points (minimize x=cost, maximize y=accuracy)."""
    order = np.argsort(xs)
    is_pareto = np.zeros(len(xs), dtype=bool)
    best_y = -np.inf
    for i in order:
        if ys[i] > best_y:
            is_pareto[i] = True
            best_y = ys[i]
    return is_pareto


def plot_accuracy_vs_cost_both_milestones(
    save_path: str = "results/figures/fig_m2_5_accuracy_vs_cost_both_milestones.png",
) -> pd.DataFrame:
    """
    Build unified Accuracy vs. Cost dataset covering EVERY configuration of BOTH
    Milestone 1 and Milestone 2, save CSV, and plot Pareto frontiers.
    """
    records: List[Dict[str, Any]] = []

    # 1. Milestone 1 Feature Sets (Table 1.2)
    t12_path = "results/tables/table_1_2_feature_sets.csv"
    if os.path.exists(t12_path):
        df12 = pd.read_csv(t12_path)
        for _, r in df12.iterrows():
            extract_ms = float(r.get("extract_ms_per_image", 0.0))
            pred_ms = float(r.get("pred_ms_per_image_best_knn", 0.0))
            records.append({
                "milestone": "Milestone 1 (K-NN)",
                "config": f"M1 {r['feature_set']} (K={int(r['best_K'])})",
                "test_accuracy_pct": float(r["test_knn_acc"]) * 100.0,
                "inference_ms": max(extract_ms + pred_ms, 0.01),
                "storage_mb": max(float(r.get("memory_mb", 1.0)), 0.1),
            })

    # 2. Milestone 1 mRMR (Table 1.4)
    t14_path = "results/tables/table_1_4_mrmr.csv"
    t15_path = "results/tables/table_1_5_cost.csv"
    if os.path.exists(t14_path):
        df14 = pd.read_csv(t14_path)
        all_extract_ms = 47.83
        if os.path.exists(t12_path):
            df12 = pd.read_csv(t12_path)
            sub_all = df12[df12["feature_set"] == "all"]
            if len(sub_all) > 0:
                all_extract_ms = float(sub_all["extract_ms_per_image"].iloc[0])
        for _, r in df14.iterrows():
            k_f = int(r["k_features"])
            mem_mb = float(k_f * 7349 * 4 / (1024 ** 2))
            records.append({
                "milestone": "Milestone 1 (mRMR)",
                "config": f"M1 mRMR k={k_f}",
                "test_accuracy_pct": float(r["test_accuracy"]) * 100.0,
                "inference_ms": max(all_extract_ms + float(r.get("pred_ms_per_image", 0.05)), 0.01),
                "storage_mb": max(mem_mb, 0.1),
            })

    # 3. Milestone 2 Fine-Tuned Classifiers (Table 2.1)
    t21_path = "results/tables/table_2_1_classifiers.csv"
    if os.path.exists(t21_path):
        df21 = pd.read_csv(t21_path)
        for _, r in df21.iterrows():
            if str(r.get("arch_key", "")).startswith("m1_"):
                continue  # Avoid duplicating M1 Swin-Tiny K-NN
            records.append({
                "milestone": "Milestone 2 (Fine-Tuned)",
                "config": f"M2 {r['model']}",
                "test_accuracy_pct": float(r["test_accuracy"]) * 100.0,
                "inference_ms": max(float(r["inference_ms_per_image"]), 0.01),
                "storage_mb": max(float(r["model_size_mb"]), 0.1),
            })

    # 4. Milestone 2 HP-Tuned Best Classifier (Table 2.4)
    t24_path = "results/tables/table_2_4_hp_tuning.csv"
    if os.path.exists(t24_path):
        df24 = pd.read_csv(t24_path)
        chosen = df24[df24["is_chosen"] == True]
        if len(chosen) > 0:
            r = chosen.iloc[0]
            records.append({
                "milestone": "Milestone 2 (HP-Tuned)",
                "config": f"M2 Tuned {r['model']}",
                "test_accuracy_pct": float(r["test_accuracy_once"]) * 100.0,
                "inference_ms": max(float(r["inference_ms_per_image"]), 0.01),
                "storage_mb": max(float(r["model_size_mb"]), 0.1),
            })

    df_all = pd.DataFrame(records)
    if df_all.empty:
        print("No Milestone 1/2 result CSVs found for Accuracy vs. Cost plot.")
        return df_all

    os.makedirs("results/tables", exist_ok=True)
    df_all.to_csv("results/tables/m1_m2_accuracy_vs_cost.csv", index=False)

    palette = {
        "Milestone 1 (K-NN)": ("#3498db", "o"),
        "Milestone 1 (mRMR)": ("#9b59b6", "s"),
        "Milestone 2 (Fine-Tuned)": ("#e67e22", "^"),
        "Milestone 2 (HP-Tuned)": ("#e74c3c", "*"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    for ax, x_col, x_label in [
        (axes[0], "inference_ms", "Total Inference Time per Image (ms, log scale)"),
        (axes[1], "storage_mb", "Model / Feature Matrix Storage (MB, log scale)"),
    ]:
        for grp, (color, marker) in palette.items():
            sub = df_all[df_all["milestone"] == grp]
            if sub.empty:
                continue
            sz = 220 if marker == "*" else 85
            ax.scatter(sub[x_col], sub["test_accuracy_pct"], s=sz, c=color, marker=marker, label=grp, edgecolors="black", linewidth=0.6, zorder=4)
            for _, row in sub.iterrows():
                ax.annotate(
                    row["config"],
                    (row[x_col], row["test_accuracy_pct"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=7.5,
                    alpha=0.9,
                )

        # Pareto frontier
        mask = _pareto_frontier(df_all[x_col].values, df_all["test_accuracy_pct"].values)
        p_df = df_all[mask].sort_values(x_col)
        ax.plot(p_df[x_col], p_df["test_accuracy_pct"], "--", color="#2c3e50", linewidth=1.8, alpha=0.7, label="Pareto Frontier", zorder=3)

        ax.set_xscale("log")
        ax.set_xlabel(x_label, fontsize=10.5)
        ax.set_ylabel("TEST Accuracy (%)", fontsize=10.5)
        ax.grid(True, which="both", linestyle=":", alpha=0.55)
        ax.legend(fontsize=8.5, loc="lower right")

    plt.suptitle("Accuracy vs. Cost Across Every Configuration of Milestone 1 & Milestone 2", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")
    return df_all


def generate_all_m2_plots() -> None:
    """Run all Milestone 2 plotting routines."""
    plot_all_training_curves()
    plot_hp_vs_val_accuracy()
    plot_accuracy_vs_cost_both_milestones()


if __name__ == "__main__":
    generate_all_m2_plots()
