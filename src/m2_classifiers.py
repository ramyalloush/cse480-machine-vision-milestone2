"""
Milestone 2 — Task 1: Fine-Tuning Three ImageNet-Pretrained Classifiers.

Architectures:
  1. ResNet-50       (CNN)               — timm: resnet50.a1_in1k
  2. Swin-Tiny       (Vision Transformer) — timm: swin_tiny_patch4_window7_224.ms_in1k
  3. ConvNeXt-Tiny   (Modern ConvNet)    — timm: convnext_tiny.fb_in1k

Fair-Comparison Protocol:
  - Identical augmentation (medium), loss (CrossEntropyLoss), optimiser (AdamW),
    cosine LR schedule, epoch budget (15), and VAL early stopping (patience=4).
  - At most 8 hyper-parameter trials per model (4 structured trials: 2 LRs x 2 freeze depths).
  - Resumable via CSV checkpoints; TEST evaluated strictly ONCE per locked VAL winner.
  - All training and evaluation loops written from scratch in PyTorch.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.m2_datasets import (
    build_classification_loaders,
    count_parameters,
    get_file_size_mb,
    get_hardware_info,
    set_global_seed,
)


MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "resnet50": {
        "timm_name": "resnet50.a1_in1k",
        "family": "CNN",
        "display_name": "ResNet-50",
    },
    "swin_tiny": {
        "timm_name": "swin_tiny_patch4_window7_224.ms_in1k",
        "family": "Vision Transformer",
        "display_name": "Swin-Tiny",
    },
    "convnext_tiny": {
        "timm_name": "convnext_tiny.fb_in1k",
        "family": "Modern ConvNet",
        "display_name": "ConvNeXt-Tiny",
    },
}


def apply_freeze_policy(model: nn.Module, arch_key: str, num_frozen_stages: int) -> str:
    """
    Freeze early stages of a timm backbone while keeping later stages and the
    newly attached 37-class linear head trainable.

    num_frozen_stages:
      0 -> full fine-tuning (no frozen layers)
      1 -> freeze stem/patch_embed + stage 0 (layer1 / layers.0 / stages.0)
      2 -> freeze stem/patch_embed + stages 0..1 (layer1..2 / layers.0..1 / stages.0..1)
      3 -> freeze stem/patch_embed + stages 0..2 (only final stage + head trainable)
    """
    # Start with everything trainable
    for p in model.parameters():
        p.requires_grad = True

    if num_frozen_stages <= 0:
        return "0 stages frozen (full fine-tuning)"

    if arch_key == "resnet50":
        stage_modules = [
            [model.conv1, model.bn1],
            [model.layer1],
            [model.layer2],
            [model.layer3],
        ]
    elif arch_key == "swin_tiny":
        stage_modules = [
            [model.patch_embed],
            [model.layers[0]],
            [model.layers[1]],
            [model.layers[2]],
        ]
    elif arch_key == "convnext_tiny":
        stage_modules = [
            [model.stem],
            [model.stages[0]],
            [model.stages[1]],
            [model.stages[2]],
        ]
    else:
        raise ValueError(f"Unsupported arch_key for freeze policy: '{arch_key}'")

    # Freeze stem + first `num_frozen_stages` stages (capped at len(stage_modules))
    n_freeze = min(num_frozen_stages + 1, len(stage_modules))
    for group in stage_modules[:n_freeze]:
        for mod in group:
            for p in mod.parameters():
                p.requires_grad = False

    return f"stem + {min(num_frozen_stages, 3)} stage(s) frozen"


def build_classifier(
    arch_key: str,
    num_classes: int = 37,
    pretrained: bool = True,
    drop_rate: float = 0.1,
    num_frozen_stages: int = 1,
) -> Tuple[nn.Module, str]:
    """Create a timm classifier with a fresh 37-class head and apply freeze policy."""
    if arch_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown arch_key '{arch_key}'. Choices: {list(MODEL_REGISTRY.keys())}")
    timm_name = MODEL_REGISTRY[arch_key]["timm_name"]
    model = timm.create_model(
        timm_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )
    freeze_desc = apply_freeze_policy(model, arch_key, num_frozen_stages)
    return model, freeze_desc


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool = True,
) -> Tuple[float, float]:
    """From-scratch PyTorch training loop for one epoch with AMP."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        bs = images.size(0)
        running_loss += float(loss.item()) * bs
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += bs

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
) -> Dict[str, Any]:
    """From-scratch PyTorch evaluation loop returning loss, accuracy, macro-F1, preds, and timing."""
    model.eval()
    running_loss = 0.0
    all_preds: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, labels)

        running_loss += float(loss.item()) * images.size(0)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    total = len(y_true)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    ms_per_img = (elapsed_s * 1000.0) / max(total, 1)

    return {
        "loss": running_loss / max(total, 1),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "ms_per_image": ms_per_img,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def train_classifier_trial(
    arch_key: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    drop_rate: float = 0.1,
    label_smoothing: float = 0.1,
    num_frozen_stages: int = 1,
    max_epochs: int = 15,
    patience: int = 4,
    checkpoint_path: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train a single classifier configuration with early stopping on VAL."""
    set_global_seed(seed)
    model, freeze_desc = build_classifier(
        arch_key=arch_key,
        num_classes=37,
        pretrained=True,
        drop_rate=drop_rate,
        num_frozen_stages=num_frozen_stages,
    )
    model = model.to(device)
    param_info = count_parameters(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
    }

    best_val_acc = -1.0
    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0

    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_res = evaluate_classifier(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val_res["loss"])
        history["val_acc"].append(val_res["accuracy"])
        history["val_macro_f1"].append(val_res["macro_f1"])

        print(
            f"  [{arch_key}] Epoch {epoch:02d}/{max_epochs:02d} | "
            f"TR loss={tr_loss:.4f} acc={tr_acc*100:.2f}% | "
            f"VAL loss={val_res['loss']:.4f} acc={val_res['accuracy']*100:.2f}% F1={val_res['macro_f1']*100:.2f}%"
        )

        if val_res["accuracy"] > best_val_acc:
            best_val_acc = val_res["accuracy"]
            best_val_f1 = val_res["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [{arch_key}] Early stopping triggered at epoch {epoch} (best epoch={best_epoch}).")
                break

    train_time_sec = time.perf_counter() - t_start

    if checkpoint_path is not None and best_state is not None:
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(best_state, checkpoint_path)

    return {
        "arch_key": arch_key,
        "freeze_desc": freeze_desc,
        "best_val_acc": best_val_acc,
        "best_val_f1": best_val_f1,
        "best_epoch": best_epoch,
        "epochs_run": len(history["train_loss"]),
        "train_time_sec": train_time_sec,
        "history": history,
        "best_state": best_state,
        **param_info,
    }


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    title: str,
    save_path: str,
) -> None:
    """Save a high-DPI 37x37 confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Breed", fontsize=11)
    ax.set_ylabel("True Breed", fontsize=11)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=90, fontsize=6.5)
    ax.set_yticklabels(class_names, fontsize=6.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_best_m1_knn_row(m1_table_path: str = "results/tables/table_1_2_feature_sets.csv") -> Dict[str, Any]:
    """Read Best Milestone 1 K-NN (frozen Swin-Tiny) from Milestone 1 CSV, with documented fallback."""
    fallback = {
        "model": "Best M1 K-NN (Frozen Swin-Tiny, K=5 cosine)",
        "arch_key": "m1_swin_tiny_knn",
        "family": "Frozen ViT + K-NN",
        "best_trial_setting": "K=5, cosine (frozen)",
        "val_accuracy": 0.9212,
        "val_macro_f1": 0.9208,
        "test_accuracy": 0.8992,
        "test_macro_f1": 0.8974,
        "total_params": 27519354,
        "trainable_params": 0,
        "model_size_mb": 21.53,
        "train_time_sec": 0.0,
        "inference_ms_per_image": 6.17,  # 6.07 ms extract + 0.097 ms K-NN predict
        "confusion_matrix_path": "results/figures/cm_backbone.png",
        "hardware": "NVIDIA Tesla T4 (Milestone 1)",
    }
    if not os.path.exists(m1_table_path):
        return fallback

    df = pd.read_csv(m1_table_path)
    best_row = df.sort_values("val_knn_acc", ascending=False).iloc[0]
    extract_ms = float(best_row.get("extract_ms_per_image", 6.07))
    pred_ms = float(best_row.get("pred_ms_per_image_best_knn", 0.097))
    fallback.update({
        "model": f"Best M1 K-NN ({best_row['feature_set']}, K={int(best_row['best_K'])} {best_row['best_distance']})",
        "val_accuracy": float(best_row["val_knn_acc"]),
        "val_macro_f1": float(best_row.get("val_knn_f1", 0.9208)),
        "test_accuracy": float(best_row["test_knn_acc"]),
        "test_macro_f1": float(best_row["test_knn_f1"]),
        "model_size_mb": float(best_row.get("memory_mb", 21.53)),
        "inference_ms_per_image": extract_ms + pred_ms,
    })
    return fallback


def run_task1_classifiers(
    data_dir: str = "/content/data",
    splits_path: str = "features/splits.json",
    batch_size: int = 32,
    max_epochs: int = 15,
    patience: int = 4,
    num_workers: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Execute Task 1 fair comparison for ResNet-50, Swin-Tiny, and ConvNeXt-Tiny.
    Saves:
      - results/tables/m2_classifier_trials.csv (all <=8 trials per model)
      - results/tables/table_2_1_classifiers.csv (3 winners + Best M1 K-NN)
      - results/m2_history/cls_<arch>_best_history.json
      - checkpoints/m2_cls_<arch>_best.pt
      - results/figures/cm_m2_<arch>.png
    """
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = get_hardware_info()
    print(f"=== Milestone 2 Task 1: Fine-Tuning 3 Classifiers | {hw} ===")

    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("results/m2_history", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    train_loader, val_loader, test_loader, splits = build_classification_loaders(
        data_dir=data_dir,
        splits_path=splits_path,
        batch_size=batch_size,
        aug_strength="medium",
        num_workers=num_workers,
        seed=seed,
    )
    class_names = splits["class_names"]

    # Identical 4-trial grid (<= 8 trials per model) for fair comparison
    trial_grid = [
        {"trial_id": 1, "lr": 1e-4, "num_frozen_stages": 1, "weight_decay": 1e-2, "drop_rate": 0.1, "label_smoothing": 0.1},
        {"trial_id": 2, "lr": 3e-4, "num_frozen_stages": 1, "weight_decay": 1e-2, "drop_rate": 0.1, "label_smoothing": 0.1},
        {"trial_id": 3, "lr": 1e-4, "num_frozen_stages": 2, "weight_decay": 1e-2, "drop_rate": 0.1, "label_smoothing": 0.1},
        {"trial_id": 4, "lr": 3e-4, "num_frozen_stages": 2, "weight_decay": 1e-2, "drop_rate": 0.1, "label_smoothing": 0.1},
    ]

    trials_csv = "results/tables/m2_classifier_trials.csv"
    if os.path.exists(trials_csv):
        existing_df = pd.read_csv(trials_csv)
        trial_rows = existing_df.to_dict(orient="records")
        done_keys = {(r["arch_key"], int(r["trial_id"])) for r in trial_rows}
    else:
        trial_rows = []
        done_keys = set()

    for arch_key in ("resnet50", "swin_tiny", "convnext_tiny"):
        print(f"\n--- Architecture: {MODEL_REGISTRY[arch_key]['display_name']} ({MODEL_REGISTRY[arch_key]['timm_name']}) ---")
        for cfg in trial_grid:
            key = (arch_key, cfg["trial_id"])
            ckpt_path = f"checkpoints/m2_cls_{arch_key}_trial{cfg['trial_id']}.pt"
            hist_path = f"results/m2_history/cls_{arch_key}_trial{cfg['trial_id']}.json"

            if key in done_keys and os.path.exists(ckpt_path):
                print(f"  Skipping completed {arch_key} trial {cfg['trial_id']} (found in CSV + checkpoint).")
                continue

            print(f"  Running trial {cfg['trial_id']}/4: lr={cfg['lr']}, frozen_stages={cfg['num_frozen_stages']}")
            res = train_classifier_trial(
                arch_key=arch_key,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                lr=cfg["lr"],
                weight_decay=cfg["weight_decay"],
                drop_rate=cfg["drop_rate"],
                label_smoothing=cfg["label_smoothing"],
                num_frozen_stages=cfg["num_frozen_stages"],
                max_epochs=max_epochs,
                patience=patience,
                checkpoint_path=ckpt_path,
                seed=seed,
            )

            with open(hist_path, "w", encoding="utf-8") as fp:
                json.dump(res["history"], fp, indent=2)

            row = {
                "arch_key": arch_key,
                "trial_id": cfg["trial_id"],
                "lr": cfg["lr"],
                "weight_decay": cfg["weight_decay"],
                "drop_rate": cfg["drop_rate"],
                "label_smoothing": cfg["label_smoothing"],
                "num_frozen_stages": cfg["num_frozen_stages"],
                "freeze_desc": res["freeze_desc"],
                "best_val_acc": res["best_val_acc"],
                "best_val_f1": res["best_val_f1"],
                "best_epoch": res["best_epoch"],
                "epochs_run": res["epochs_run"],
                "train_time_sec": res["train_time_sec"],
                "total_params": res["total_params"],
                "trainable_params": res["trainable_params"],
                "checkpoint_path": ckpt_path,
                "history_path": hist_path,
            }
            trial_rows.append(row)
            pd.DataFrame(trial_rows).to_csv(trials_csv, index=False)

    # Select best VAL trial per architecture and evaluate ONCE on TEST
    df_trials = pd.read_csv(trials_csv)
    summary_rows: List[Dict[str, Any]] = []
    criterion_eval = nn.CrossEntropyLoss()

    for arch_key in ("resnet50", "swin_tiny", "convnext_tiny"):
        sub = df_trials[df_trials["arch_key"] == arch_key].sort_values("best_val_acc", ascending=False)
        best = sub.iloc[0]

        best_ckpt = f"checkpoints/m2_cls_{arch_key}_best.pt"
        src_ckpt = str(best["checkpoint_path"])
        state = torch.load(src_ckpt, map_location="cpu", weights_only=True)
        torch.save(state, best_ckpt)

        # Copy best history to canonical path
        with open(str(best["history_path"]), "r", encoding="utf-8") as fp:
            best_hist = json.load(fp)
        with open(f"results/m2_history/cls_{arch_key}_best_history.json", "w", encoding="utf-8") as fp:
            json.dump(best_hist, fp, indent=2)

        model, _ = build_classifier(
            arch_key=arch_key,
            num_classes=37,
            pretrained=False,
            drop_rate=float(best["drop_rate"]),
            num_frozen_stages=int(best["num_frozen_stages"]),
        )
        model.load_state_dict(state)
        model = model.to(device)

        print(f"\n>>> Evaluating locked VAL winner for {arch_key} (trial {int(best['trial_id'])}) ONCE on TEST...")
        test_res = evaluate_classifier(model, test_loader, criterion_eval, device)

        cm_path = f"results/figures/cm_m2_{arch_key}.png"
        save_confusion_matrix_plot(
            test_res["y_true"],
            test_res["y_pred"],
            class_names,
            title=f"{MODEL_REGISTRY[arch_key]['display_name']} — TEST Confusion Matrix (Acc={test_res['accuracy']*100:.2f}%)",
            save_path=cm_path,
        )

        summary_rows.append({
            "model": MODEL_REGISTRY[arch_key]["display_name"],
            "arch_key": arch_key,
            "family": MODEL_REGISTRY[arch_key]["family"],
            "best_trial_setting": f"lr={best['lr']}, frozen={int(best['num_frozen_stages'])}, ep={int(best['best_epoch'])}",
            "val_accuracy": float(best["best_val_acc"]),
            "val_macro_f1": float(best["best_val_f1"]),
            "test_accuracy": float(test_res["accuracy"]),
            "test_macro_f1": float(test_res["macro_f1"]),
            "total_params": int(best["total_params"]),
            "trainable_params": int(best["trainable_params"]),
            "model_size_mb": get_file_size_mb(best_ckpt),
            "train_time_sec": float(best["train_time_sec"]),
            "inference_ms_per_image": float(test_res["ms_per_image"]),
            "confusion_matrix_path": cm_path,
            "hardware": hw,
        })

    # Append Best Milestone 1 K-NN row for direct Table 2.1 comparison
    summary_rows.append(load_best_m1_knn_row())

    df_t21 = pd.DataFrame(summary_rows)
    df_t21.to_csv("results/tables/table_2_1_classifiers.csv", index=False)

    # Save winner metadata for Task 1b (Hyper-parameter tuning)
    fine_tuned_only = df_t21[df_t21["arch_key"].isin(["resnet50", "swin_tiny", "convnext_tiny"])]
    winner = fine_tuned_only.sort_values("val_accuracy", ascending=False).iloc[0]
    winner_meta = {
        "best_arch_key": str(winner["arch_key"]),
        "best_model_name": str(winner["model"]),
        "val_accuracy": float(winner["val_accuracy"]),
        "test_accuracy": float(winner["test_accuracy"]),
    }
    with open("results/m2_history/task1_winner.json", "w", encoding="utf-8") as fp:
        json.dump(winner_meta, fp, indent=2)

    print("\n================ TABLE 2.1: CLASSIFIERS ================")
    print(df_t21[["model", "val_accuracy", "test_accuracy", "test_macro_f1", "total_params", "model_size_mb", "train_time_sec", "inference_ms_per_image"]].to_string(index=False))
    print(f"\n>>> Task 1 VAL Winner (proceeds to Task 1b HP Tuning): {winner_meta['best_model_name']} (VAL={winner_meta['val_accuracy']*100:.2f}%)")
    return df_t21


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Milestone 2 Task 1: Fine-Tune 3 Classifiers")
    parser.add_argument("--data-dir", type=str, default="/content/data")
    parser.add_argument("--splits-path", type=str, default="features/splits.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_task1_classifiers(
        data_dir=args.data_dir,
        splits_path=args.splits_path,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        num_workers=args.num_workers,
        seed=args.seed,
    )
