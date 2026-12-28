"""
Milestone 2 — Task 2: Semantic Segmentation (U-Net with Pretrained ResNet-34 Encoder).

Protocol:
  - Model: segmentation_models_pytorch.Unet(encoder_name="resnet34", encoder_weights="imagenet", classes=3).
  - Input/Target size: 256x256 (bilinear for RGB, NEAREST-NEIGHBOUR for masks).
  - Trimap classes: 0 = pet, 1 = background, 2 = border.
  - Loss: pixel-wise nn.CrossEntropyLoss().
  - Tunes (learning_rate, epochs) on VAL; evaluates best locked model ONCE on TEST.
  - Reports Mean IoU, per-class IoU (pet, background, border), pixel accuracy,
    training time, and inference time in `results/tables/table_2_2_semantic_seg.csv`.
  - Saves packed binary TEST pet masks (`results/m2_history/semantic_test_pet_masks.npz`)
    for exact 1-to-1 pet-class IoU comparison with Mask R-CNN in Task 3.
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
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.m2_datasets import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    TRIMAP_CLASS_NAMES,
    build_semantic_seg_loaders,
    count_parameters,
    get_file_size_mb,
    get_hardware_info,
    set_global_seed,
)


def build_semantic_unet(
    encoder_name: str = "resnet34",
    encoder_weights: Optional[str] = "imagenet",
    num_classes: int = 3,
) -> nn.Module:
    """Build U-Net with a pretrained ResNet-34 encoder for 3-class trimap segmentation."""
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
    )


def update_confusion_matrix(
    cm: np.ndarray,
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = 3,
) -> np.ndarray:
    """Accumulate pixel-level confusion matrix (rows=true, cols=pred)."""
    mask = (targets >= 0) & (targets < num_classes)
    hist = np.bincount(
        num_classes * targets[mask].astype(np.int64) + preds[mask].astype(np.int64),
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    cm += hist
    return cm


def compute_segmentation_metrics_from_cm(cm: np.ndarray) -> Dict[str, float]:
    """Compute pixel accuracy, per-class IoU, and mean IoU from a confusion matrix."""
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = tp + fp + fn

    per_class_iou = np.where(denom > 0, tp / np.maximum(denom, 1e-12), 0.0)
    pixel_acc = float(tp.sum() / max(cm.sum(), 1))
    mean_iou = float(per_class_iou.mean())

    return {
        "mean_iou": mean_iou,
        "iou_pet": float(per_class_iou[0]),
        "iou_background": float(per_class_iou[1]),
        "iou_border": float(per_class_iou[2]),
        "pixel_accuracy": pixel_acc,
    }


def train_seg_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool = True,
) -> float:
    """From-scratch PyTorch semantic segmentation training loop for one epoch."""
    model.train()
    running_loss = 0.0
    total_imgs = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = images.size(0)
        running_loss += float(loss.item()) * bs
        total_imgs += bs

    return running_loss / max(total_imgs, 1)


@torch.no_grad()
def evaluate_semantic_seg(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True,
    return_pet_masks: bool = False,
) -> Dict[str, Any]:
    """Evaluate semantic segmentation model, returning IoU metrics, pixel accuracy, and timing."""
    model.eval()
    running_loss = 0.0
    total_imgs = 0
    cm = np.zeros((3, 3), dtype=np.int64)
    pet_masks_list: List[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks)

        bs = images.size(0)
        running_loss += float(loss.item()) * bs
        total_imgs += bs

        preds_np = logits.argmax(dim=1).cpu().numpy()
        masks_np = masks.cpu().numpy()
        update_confusion_matrix(cm, preds_np, masks_np, num_classes=3)

        if return_pet_masks:
            pet_masks_list.append((preds_np == 0).astype(np.uint8))

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    metrics = compute_segmentation_metrics_from_cm(cm)
    metrics["loss"] = running_loss / max(total_imgs, 1)
    metrics["ms_per_image"] = (elapsed_s * 1000.0) / max(total_imgs, 1)
    if return_pet_masks:
        metrics["pet_masks"] = np.concatenate(pet_masks_list, axis=0)
    return metrics


def _denormalize_img(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized (3, H, W) tensor back to uint8 RGB (H, W, 3)."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (tensor.cpu() * std + mean).clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (img * 255.0).astype(np.uint8)


def colorize_trimap(mask: np.ndarray) -> np.ndarray:
    """Colorize 0=pet (teal), 1=background (dark slate), 2=border (amber)."""
    palette = np.array([
        [46, 204, 113],   # 0: pet (emerald)
        [30, 39, 46],     # 1: background (dark)
        [243, 156, 18],   # 2: border (amber)
    ], dtype=np.uint8)
    return palette[np.clip(mask, 0, 2)]


def save_semantic_predictions_figure(
    model: nn.Module,
    test_dataset,
    sample_indices: List[int],
    device: torch.device,
    save_path: str = "results/figures/fig_m2_semantic_predictions.png",
) -> None:
    """Plot RGB image, Ground Truth trimap, and U-Net Predicted trimap side by side."""
    model.eval()
    n = len(sample_indices)
    fig, axes = plt.subplots(n, 3, figsize=(10.5, 3.2 * n))
    if n == 1:
        axes = axes[None, :]

    with torch.no_grad():
        for row_i, ds_idx in enumerate(sample_indices):
            img_t, gt_t = test_dataset[ds_idx]
            logits = model(img_t.unsqueeze(0).to(device))
            pred_np = logits.argmax(dim=1).squeeze(0).cpu().numpy()
            gt_np = gt_t.numpy()
            rgb = _denormalize_img(img_t)

            # Per-image pet IoU
            inter = np.logical_and(pred_np == 0, gt_np == 0).sum()
            union = np.logical_or(pred_np == 0, gt_np == 0).sum()
            pet_iou = inter / max(union, 1)

            axes[row_i, 0].imshow(rgb)
            axes[row_i, 0].set_title(f"TEST #{ds_idx} Input", fontsize=10)
            axes[row_i, 1].imshow(colorize_trimap(gt_np))
            axes[row_i, 1].set_title("Ground Truth Trimap", fontsize=10)
            axes[row_i, 2].imshow(colorize_trimap(pred_np))
            axes[row_i, 2].set_title(f"U-Net Pred (Pet IoU={pet_iou:.3f})", fontsize=10)
            for c in range(3):
                axes[row_i, c].axis("off")

    plt.suptitle("Semantic Segmentation (U-Net ResNet-34): Predictions vs. Ground Truth\n(Green=Pet, Dark=Background, Amber=Border)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_task2_semantic_seg(
    data_dir: str = "/content/data",
    splits_path: str = "features/splits.json",
    batch_size: int = 16,
    num_workers: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    """Train and tune U-Net (ResNet-34) on VAL, evaluate best ONCE on TEST."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = get_hardware_info()
    print(f"=== Milestone 2 Task 2: Semantic Segmentation (U-Net ResNet-34) | {hw} ===")

    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("results/m2_history", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    train_loader, val_loader, test_loader, _ = build_semantic_seg_loaders(
        data_dir=data_dir,
        splits_path=splits_path,
        batch_size=batch_size,
        image_size=256,
        num_workers=num_workers,
        seed=seed,
    )

    # Tune (learning_rate, epochs) on VAL
    settings = [
        {"setting_id": 1, "lr": 1e-4, "epochs": 10},
        {"setting_id": 2, "lr": 3e-4, "epochs": 10},
        {"setting_id": 3, "lr": 1e-4, "epochs": 15},
        {"setting_id": 4, "lr": 3e-4, "epochs": 15},
    ]

    csv_path = "results/tables/table_2_2_semantic_seg.csv"
    if os.path.exists(csv_path):
        existing_df = pd.read_csv(csv_path)
        rows = existing_df.to_dict(orient="records")
        done_ids = {int(r["setting_id"]) for r in rows}
    else:
        rows = []
        done_ids = set()

    criterion = nn.CrossEntropyLoss()

    for cfg in settings:
        sid = cfg["setting_id"]
        ckpt_path = f"checkpoints/m2_semseg_s{sid}.pt"
        hist_path = f"results/m2_history/semseg_s{sid}.json"

        if sid in done_ids and os.path.exists(ckpt_path):
            print(f"  Skipping completed semantic seg setting {sid} (lr={cfg['lr']}, epochs={cfg['epochs']}).")
            continue

        print(f"\n--- Semantic Seg Setting {sid}/4: lr={cfg['lr']}, epochs={cfg['epochs']} ---")
        set_global_seed(seed)
        model = build_semantic_unet(encoder_name="resnet34", encoder_weights="imagenet", num_classes=3).to(device)
        param_info = count_parameters(model)

        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-6)
        scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

        history = {"train_loss": [], "val_loss": [], "val_mean_iou": [], "val_pixel_acc": []}
        best_val_miou = -1.0
        best_val_metrics: Dict[str, Any] = {}
        best_state = None

        t0 = time.perf_counter()
        for ep in range(1, cfg["epochs"] + 1):
            tr_loss = train_seg_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
            val_res = evaluate_semantic_seg(model, val_loader, criterion, device)
            scheduler.step()

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(val_res["loss"])
            history["val_mean_iou"].append(val_res["mean_iou"])
            history["val_pixel_acc"].append(val_res["pixel_accuracy"])

            print(
                f"  Epoch {ep:02d}/{cfg['epochs']:02d} | TR loss={tr_loss:.4f} | "
                f"VAL loss={val_res['loss']:.4f} mIoU={val_res['mean_iou']*100:.2f}% "
                f"(Pet={val_res['iou_pet']*100:.2f}%, Bg={val_res['iou_background']*100:.2f}%, Border={val_res['iou_border']*100:.2f}%) "
                f"PixAcc={val_res['pixel_accuracy']*100:.2f}%"
            )

            if val_res["mean_iou"] > best_val_miou:
                best_val_miou = val_res["mean_iou"]
                best_val_metrics = val_res
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        train_time_sec = time.perf_counter() - t0
        torch.save(best_state, ckpt_path)
        with open(hist_path, "w", encoding="utf-8") as fp:
            json.dump(history, fp, indent=2)

        rows.append({
            "setting_id": sid,
            "model": "U-Net (ResNet-34)",
            "lr": cfg["lr"],
            "epochs": cfg["epochs"],
            "val_mean_iou": best_val_metrics["mean_iou"],
            "val_iou_pet": best_val_metrics["iou_pet"],
            "val_iou_background": best_val_metrics["iou_background"],
            "val_iou_border": best_val_metrics["iou_border"],
            "val_pixel_acc": best_val_metrics["pixel_accuracy"],
            "train_time_sec": train_time_sec,
            "val_inference_ms_per_image": best_val_metrics["ms_per_image"],
            "total_params": param_info["total_params"],
            "model_size_mb": get_file_size_mb(ckpt_path),
            "is_chosen": False,
            "test_mean_iou": np.nan,
            "test_iou_pet": np.nan,
            "test_iou_background": np.nan,
            "test_iou_border": np.nan,
            "test_pixel_acc": np.nan,
            "test_inference_ms_per_image": np.nan,
            "hardware": hw,
        })
        pd.DataFrame(rows).sort_values("setting_id").to_csv(csv_path, index=False)

    # Select best VAL setting and evaluate ONCE on TEST
    df = pd.read_csv(csv_path).sort_values("setting_id").reset_index(drop=True)
    best_idx = int(df["val_mean_iou"].idxmax())
    best_sid = int(df.loc[best_idx, "setting_id"])

    best_ckpt = "checkpoints/m2_semseg_best.pt"
    state = torch.load(f"checkpoints/m2_semseg_s{best_sid}.pt", map_location="cpu", weights_only=True)
    torch.save(state, best_ckpt)

    with open(f"results/m2_history/semseg_s{best_sid}.json", "r", encoding="utf-8") as fp:
        best_hist = json.load(fp)
    with open("results/m2_history/semseg_best_history.json", "w", encoding="utf-8") as fp:
        json.dump(best_hist, fp, indent=2)

    model = build_semantic_unet(encoder_name="resnet34", encoder_weights=None, num_classes=3)
    model.load_state_dict(state)
    model = model.to(device)

    print(f"\n>>> Evaluating locked Semantic Seg winner (Setting {best_sid}, VAL mIoU={df.loc[best_idx, 'val_mean_iou']*100:.2f}%) ONCE on TEST...")
    test_res = evaluate_semantic_seg(model, test_loader, criterion, device, return_pet_masks=True)

    # Save bit-packed TEST pet masks for exact 1-to-1 comparison with Mask R-CNN in Task 3
    pet_masks = test_res["pet_masks"]  # (N, 256, 256) uint8 in {0, 1}
    packed = np.packbits(pet_masks, axis=-1)
    np.savez_compressed(
        "results/m2_history/semantic_test_pet_masks.npz",
        packed_masks=packed,
        shape=np.array(pet_masks.shape, dtype=np.int64),
    )

    # Save visual predictions figure
    sample_indices = [0, 150, 500, 1200, 2100, 3000]
    sample_indices = [i for i in sample_indices if i < len(test_loader.dataset)]
    save_semantic_predictions_figure(model, test_loader.dataset, sample_indices, device)

    df["is_chosen"] = False
    df.loc[best_idx, "is_chosen"] = True
    df.loc[best_idx, "test_mean_iou"] = test_res["mean_iou"]
    df.loc[best_idx, "test_iou_pet"] = test_res["iou_pet"]
    df.loc[best_idx, "test_iou_background"] = test_res["iou_background"]
    df.loc[best_idx, "test_iou_border"] = test_res["iou_border"]
    df.loc[best_idx, "test_pixel_acc"] = test_res["pixel_accuracy"]
    df.loc[best_idx, "test_inference_ms_per_image"] = test_res["ms_per_image"]
    df.to_csv(csv_path, index=False)

    print("\n================ TABLE 2.2: SEMANTIC SEGMENTATION ================")
    print(df[["setting_id", "lr", "epochs", "val_mean_iou", "val_iou_pet", "val_pixel_acc", "is_chosen", "test_mean_iou", "test_iou_pet", "test_pixel_acc"]].to_string(index=False))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Milestone 2 Task 2: Semantic Segmentation")
    parser.add_argument("--data-dir", type=str, default="/content/data")
    parser.add_argument("--splits-path", type=str, default="features/splits.json")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_task2_semantic_seg(
        data_dir=args.data_dir,
        splits_path=args.splits_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
