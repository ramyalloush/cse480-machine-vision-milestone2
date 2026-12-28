"""
Milestone 2 — Task 3: Instance Segmentation (COCO-Pretrained Mask R-CNN).

Protocol:
  - Model: torchvision.models.detection.maskrcnn_resnet50_fpn_v2 (COCO pretrained),
    replacing box_predictor & mask_predictor for 2 classes (0=background, 1=pet).
  - Border-pixel policy: PET PIXELS ONLY (`trimap == 1`, border excluded) for a clean
    1-to-1 correspondence with Semantic Segmentation's pet class (class 0).
  - Loss: Mask R-CNN built-in multi-task loss (RPN objectness/box + RoI cls/box/mask).
  - Tunes (learning_rate, epochs) on VAL; evaluates locked best model ONCE on TEST.
  - Reports Box AP@0.5, Box AP@0.5:0.95, Mask AP@0.5, Mask AP@0.5:0.95, and inference time
    via `torchmetrics.detection.MeanAveragePrecision` in `results/tables/table_2_3_instance_seg.csv`.
  - Directly compares pet-class IoU of Mask R-CNN vs. U-Net Semantic Segmentation
    on the EXACT SAME TEST images, saving `results/tables/m2_pet_iou_comparison.csv`
    and side-by-side visual examples (`results/figures/fig_m2_semantic_vs_instance.png`).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from src.m2_datasets import (
    build_instance_seg_loaders,
    count_parameters,
    get_file_size_mb,
    get_hardware_info,
    set_global_seed,
)


def build_mask_rcnn(
    num_classes: int = 2,
    pretrained: bool = True,
    trainable_backbone_layers: int = 3,
) -> torch.nn.Module:
    """
    Load COCO-pretrained Mask R-CNN ResNet-50 FPN v2 and attach fresh 2-class
    box & mask heads (0=background, 1=pet).
    """
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = maskrcnn_resnet50_fpn_v2(
        weights=weights,
        trainable_backbone_layers=trainable_backbone_layers,
    )
    in_features_box = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features_box, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def combine_instance_masks_to_pet_mask(
    pred_dict: Dict[str, torch.Tensor],
    height: int,
    width: int,
    score_thresh: float = 0.5,
    mask_thresh: float = 0.5,
) -> np.ndarray:
    """
    Combine Mask R-CNN instance predictions for a single image into one binary
    pet mask of shape (H, W) with values in {0, 1}.
    """
    scores = pred_dict["scores"].detach().cpu().numpy()
    masks = pred_dict["masks"].detach().cpu().numpy()  # (N, 1, H, W)
    keep = scores >= score_thresh
    if not np.any(keep):
        # Fallback: if at least one detection exists above 0.1, take top-1 so recall isn't artificially zeroed
        if len(scores) > 0 and scores[0] >= 0.1:
            return (masks[0, 0] > mask_thresh).astype(np.uint8)
        return np.zeros((height, width), dtype=np.uint8)

    selected = masks[keep, 0] > mask_thresh
    return np.any(selected, axis=0).astype(np.uint8)


def train_maskrcnn_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool = True,
) -> Dict[str, float]:
    """From-scratch PyTorch training loop for one Mask R-CNN epoch."""
    model.train()
    total_loss_sum = 0.0
    total_batches = 0

    for images, targets in loader:
        # Filter out any image with zero boxes (rare degenerate trimap edge case)
        valid_pairs = [(img, tgt) for img, tgt in zip(images, targets) if tgt["boxes"].shape[0] > 0]
        if not valid_pairs:
            continue

        imgs_dev = [img.to(device) for img, _ in valid_pairs]
        tgts_dev = [{k: v.to(device) for k, v in tgt.items()} for _, tgt in valid_pairs]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            loss_dict = model(imgs_dev, tgts_dev)
            loss = sum(loss_dict.values())

        if not torch.isfinite(loss):
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss_sum += float(loss.item())
        total_batches += 1

    return {"train_loss": total_loss_sum / max(total_batches, 1)}


@torch.no_grad()
def evaluate_mask_rcnn(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    score_thresh: float = 0.5,
    mask_thresh: float = 0.5,
    collect_pet_masks: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate Mask R-CNN using torchmetrics MeanAveragePrecision (bbox & segm)
    and also compute dataset-level pet-class binary IoU.
    """
    from torchmetrics.detection.mean_ap import MeanAveragePrecision

    model.eval()
    map_metric = MeanAveragePrecision(iou_type=["bbox", "segm"])

    total_imgs = 0
    pet_inter = 0
    pet_union = 0
    per_img_pet_ious: List[float] = []
    pred_pet_masks: List[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for images, targets in loader:
        imgs_dev = [img.to(device) for img in images]
        outputs = model(imgs_dev)
        total_imgs += len(images)

        preds_tm = []
        tgts_tm = []
        for out, tgt in zip(outputs, targets):
            h, w = int(tgt["masks"].shape[-2]), int(tgt["masks"].shape[-1])
            # Torchmetrics expects bool masks of shape (N, H, W)
            pred_masks_bool = (out["masks"].detach().cpu().squeeze(1) > mask_thresh) if out["masks"].numel() > 0 else torch.zeros((0, h, w), dtype=torch.bool)
            preds_tm.append({
                "boxes": out["boxes"].detach().cpu(),
                "scores": out["scores"].detach().cpu(),
                "labels": out["labels"].detach().cpu(),
                "masks": pred_masks_bool,
            })
            tgts_tm.append({
                "boxes": tgt["boxes"].cpu(),
                "labels": tgt["labels"].cpu(),
                "masks": tgt["masks"].cpu().to(torch.bool),
            })

            # Pet-class binary IoU (pixel-level, directly comparable to semantic seg)
            pred_bin = combine_instance_masks_to_pet_mask(out, h, w, score_thresh=score_thresh, mask_thresh=mask_thresh)
            gt_bin = tgt["masks"][0].cpu().numpy().astype(np.uint8) if tgt["masks"].shape[0] > 0 else np.zeros((h, w), dtype=np.uint8)
            inter = int(np.logical_and(pred_bin == 1, gt_bin == 1).sum())
            union = int(np.logical_or(pred_bin == 1, gt_bin == 1).sum())
            pet_inter += inter
            pet_union += union
            per_img_pet_ious.append(inter / max(union, 1))
            if collect_pet_masks:
                pred_pet_masks.append(pred_bin)

        map_metric.update(preds_tm, tgts_tm)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    res = map_metric.compute()
    out_metrics: Dict[str, Any] = {
        "box_ap_50": float(res["bbox_map_50"].item()),
        "box_ap_50_95": float(res["bbox_map"].item()),
        "mask_ap_50": float(res["segm_map_50"].item()),
        "mask_ap_50_95": float(res["segm_map"].item()),
        "pet_iou_global": float(pet_inter / max(pet_union, 1)),
        "pet_iou_mean_per_image": float(np.mean(per_img_pet_ious)),
        "ms_per_image": (elapsed_s * 1000.0) / max(total_imgs, 1),
    }
    if collect_pet_masks:
        out_metrics["pet_masks"] = np.stack(pred_pet_masks, axis=0)
        out_metrics["per_img_pet_ious"] = np.array(per_img_pet_ious, dtype=np.float32)
    return out_metrics


def save_semantic_vs_instance_figure(
    model: torch.nn.Module,
    test_dataset,
    sem_pet_masks: Optional[np.ndarray],
    sample_indices: List[int],
    device: torch.device,
    save_path: str = "results/figures/fig_m2_semantic_vs_instance.png",
) -> None:
    """
    Side-by-side comparison on identical TEST images:
      Col 0: Input RGB
      Col 1: Ground Truth Pet Mask (trimap == 1)
      Col 2: U-Net Semantic Pet Mask (+ per-image IoU)
      Col 3: Mask R-CNN Instance Pet Mask + Bounding Box (+ per-image IoU)
    """
    model.eval()
    n = len(sample_indices)
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.2 * n))
    if n == 1:
        axes = axes[None, :]

    with torch.no_grad():
        for row_i, ds_idx in enumerate(sample_indices):
            img_t, tgt = test_dataset[ds_idx]
            out = model([img_t.to(device)])[0]

            rgb = (img_t.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
            h, w = rgb.shape[:2]
            gt_bin = tgt["masks"][0].numpy().astype(np.uint8) if tgt["masks"].shape[0] > 0 else np.zeros((h, w), dtype=np.uint8)
            inst_bin = combine_instance_masks_to_pet_mask(out, h, w)

            inst_iou = np.logical_and(inst_bin == 1, gt_bin == 1).sum() / max(np.logical_or(inst_bin == 1, gt_bin == 1).sum(), 1)

            axes[row_i, 0].imshow(rgb)
            axes[row_i, 0].set_title(f"TEST #{ds_idx} Input", fontsize=9.5)

            axes[row_i, 1].imshow(rgb)
            axes[row_i, 1].imshow(np.ma.masked_where(gt_bin == 0, gt_bin), cmap="Greens", alpha=0.55, vmin=0, vmax=1)
            axes[row_i, 1].set_title("GT Pet Mask (trimap==1)", fontsize=9.5)

            axes[row_i, 2].imshow(rgb)
            if sem_pet_masks is not None and ds_idx < len(sem_pet_masks):
                sem_bin = sem_pet_masks[ds_idx]
                sem_iou = np.logical_and(sem_bin == 1, gt_bin == 1).sum() / max(np.logical_or(sem_bin == 1, gt_bin == 1).sum(), 1)
                axes[row_i, 2].imshow(np.ma.masked_where(sem_bin == 0, sem_bin), cmap="winter", alpha=0.55, vmin=0, vmax=1)
                axes[row_i, 2].set_title(f"U-Net Semantic (IoU={sem_iou:.3f})", fontsize=9.5)
            else:
                axes[row_i, 2].set_title("U-Net Semantic (N/A)", fontsize=9.5)

            axes[row_i, 3].imshow(rgb)
            axes[row_i, 3].imshow(np.ma.masked_where(inst_bin == 0, inst_bin), cmap="autumn", alpha=0.55, vmin=0, vmax=1)
            scores = out["scores"].detach().cpu().numpy()
            boxes = out["boxes"].detach().cpu().numpy()
            for box, sc in zip(boxes, scores):
                if sc >= 0.5:
                    rect = patches.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], linewidth=2, edgecolor="yellow", facecolor="none")
                    axes[row_i, 3].add_patch(rect)
                    axes[row_i, 3].text(box[0], max(box[1] - 4, 2), f"pet {sc:.2f}", color="yellow", fontsize=8, fontweight="bold", bbox=dict(facecolor="black", alpha=0.5, pad=1))
            axes[row_i, 3].set_title(f"Mask R-CNN (IoU={inst_iou:.3f})", fontsize=9.5)

            for c in range(4):
                axes[row_i, c].axis("off")

    plt.suptitle("Semantic (U-Net) vs. Instance (Mask R-CNN) Pet Segmentation on Identical TEST Images", fontsize=12, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_task3_instance_seg(
    data_dir: str = "/content/data",
    splits_path: str = "features/splits.json",
    batch_size: int = 8,
    num_workers: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    """Fine-tune Mask R-CNN on VAL settings, evaluate best ONCE on TEST, compare vs U-Net."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = get_hardware_info()
    print(f"=== Milestone 2 Task 3: Instance Segmentation (Mask R-CNN, Pet Only) | {hw} ===")

    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("results/m2_history", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    train_loader, val_loader, test_loader, _ = build_instance_seg_loaders(
        data_dir=data_dir,
        splits_path=splits_path,
        batch_size=batch_size,
        image_size=256,
        merge_border=False,  # Pet pixels only (trimap == 1)
        num_workers=num_workers,
        seed=seed,
    )

    settings = [
        {"setting_id": 1, "lr": 1e-4, "epochs": 6},
        {"setting_id": 2, "lr": 2e-4, "epochs": 6},
        {"setting_id": 3, "lr": 1e-4, "epochs": 10},
    ]

    csv_path = "results/tables/table_2_3_instance_seg.csv"
    if os.path.exists(csv_path):
        existing_df = pd.read_csv(csv_path)
        rows = existing_df.to_dict(orient="records")
        done_ids = {int(r["setting_id"]) for r in rows}
    else:
        rows = []
        done_ids = set()

    for cfg in settings:
        sid = cfg["setting_id"]
        ckpt_path = f"checkpoints/m2_maskrcnn_s{sid}.pt"
        hist_path = f"results/m2_history/maskrcnn_s{sid}.json"

        if sid in done_ids and os.path.exists(ckpt_path):
            print(f"  Skipping completed Mask R-CNN setting {sid} (lr={cfg['lr']}, epochs={cfg['epochs']}).")
            continue

        print(f"\n--- Mask R-CNN Setting {sid}/3: lr={cfg['lr']}, epochs={cfg['epochs']} ---")
        set_global_seed(seed)
        model = build_mask_rcnn(num_classes=2, pretrained=True, trainable_backbone_layers=3).to(device)
        param_info = count_parameters(model)

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-6)
        scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

        history = {"train_loss": [], "val_box_ap50": [], "val_mask_ap50": [], "val_mask_ap50_95": []}
        best_val_mask_ap = -1.0
        best_val_metrics: Dict[str, Any] = {}
        best_state = None

        t0 = time.perf_counter()
        for ep in range(1, cfg["epochs"] + 1):
            tr = train_maskrcnn_one_epoch(model, train_loader, optimizer, scaler, device)
            val_res = evaluate_mask_rcnn(model, val_loader, device)
            scheduler.step()

            history["train_loss"].append(tr["train_loss"])
            history["val_box_ap50"].append(val_res["box_ap_50"])
            history["val_mask_ap50"].append(val_res["mask_ap_50"])
            history["val_mask_ap50_95"].append(val_res["mask_ap_50_95"])

            print(
                f"  Epoch {ep:02d}/{cfg['epochs']:02d} | TR loss={tr['train_loss']:.4f} | "
                f"VAL BoxAP@50={val_res['box_ap_50']*100:.2f}% BoxAP={val_res['box_ap_50_95']*100:.2f}% | "
                f"MaskAP@50={val_res['mask_ap_50']*100:.2f}% MaskAP={val_res['mask_ap_50_95']*100:.2f}% | "
                f"PetIoU={val_res['pet_iou_global']*100:.2f}%"
            )

            if val_res["mask_ap_50_95"] > best_val_mask_ap:
                best_val_mask_ap = val_res["mask_ap_50_95"]
                best_val_metrics = val_res
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        train_time_sec = time.perf_counter() - t0
        torch.save(best_state, ckpt_path)
        with open(hist_path, "w", encoding="utf-8") as fp:
            json.dump(history, fp, indent=2)

        rows.append({
            "setting_id": sid,
            "model": "Mask R-CNN (ResNet-50 FPN v2)",
            "border_policy": "pet_only (trimap == 1)",
            "lr": cfg["lr"],
            "epochs": cfg["epochs"],
            "val_box_ap_50": best_val_metrics["box_ap_50"],
            "val_box_ap_50_95": best_val_metrics["box_ap_50_95"],
            "val_mask_ap_50": best_val_metrics["mask_ap_50"],
            "val_mask_ap_50_95": best_val_metrics["mask_ap_50_95"],
            "val_pet_iou": best_val_metrics["pet_iou_global"],
            "train_time_sec": train_time_sec,
            "val_inference_ms_per_image": best_val_metrics["ms_per_image"],
            "total_params": param_info["total_params"],
            "trainable_params": param_info["trainable_params"],
            "model_size_mb": get_file_size_mb(ckpt_path),
            "is_chosen": False,
            "test_box_ap_50": np.nan,
            "test_box_ap_50_95": np.nan,
            "test_mask_ap_50": np.nan,
            "test_mask_ap_50_95": np.nan,
            "test_pet_iou": np.nan,
            "test_inference_ms_per_image": np.nan,
            "hardware": hw,
        })
        pd.DataFrame(rows).sort_values("setting_id").to_csv(csv_path, index=False)

    # Select best VAL setting and evaluate ONCE on TEST
    df = pd.read_csv(csv_path).sort_values("setting_id").reset_index(drop=True)
    best_idx = int(df["val_mask_ap_50_95"].idxmax())
    best_sid = int(df.loc[best_idx, "setting_id"])

    best_ckpt = "checkpoints/m2_maskrcnn_best.pt"
    state = torch.load(f"checkpoints/m2_maskrcnn_s{best_sid}.pt", map_location="cpu", weights_only=True)
    torch.save(state, best_ckpt)

    with open(f"results/m2_history/maskrcnn_s{best_sid}.json", "r", encoding="utf-8") as fp:
        best_hist = json.load(fp)
    with open("results/m2_history/maskrcnn_best_history.json", "w", encoding="utf-8") as fp:
        json.dump(best_hist, fp, indent=2)

    model = build_mask_rcnn(num_classes=2, pretrained=False, trainable_backbone_layers=3)
    model.load_state_dict(state)
    model = model.to(device)

    print(f"\n>>> Evaluating locked Mask R-CNN winner (Setting {best_sid}, VAL Mask AP={df.loc[best_idx, 'val_mask_ap_50_95']*100:.2f}%) ONCE on TEST...")
    test_res = evaluate_mask_rcnn(model, test_loader, device, collect_pet_masks=True)

    df["is_chosen"] = False
    df.loc[best_idx, "is_chosen"] = True
    df.loc[best_idx, "test_box_ap_50"] = test_res["box_ap_50"]
    df.loc[best_idx, "test_box_ap_50_95"] = test_res["box_ap_50_95"]
    df.loc[best_idx, "test_mask_ap_50"] = test_res["mask_ap_50"]
    df.loc[best_idx, "test_mask_ap_50_95"] = test_res["mask_ap_50_95"]
    df.loc[best_idx, "test_pet_iou"] = test_res["pet_iou_global"]
    df.loc[best_idx, "test_inference_ms_per_image"] = test_res["ms_per_image"]
    df.to_csv(csv_path, index=False)

    # Direct Pet-Class IoU comparison against Semantic Segmentation on identical TEST images
    sem_npz = "results/m2_history/semantic_test_pet_masks.npz"
    sem_pet_masks = None
    if os.path.exists(sem_npz):
        data = np.load(sem_npz)
        shape = tuple(data["shape"])
        sem_pet_masks = np.unpackbits(data["packed_masks"], axis=-1)[:, :, :shape[2]]

        sem_inter, sem_union = 0, 0
        sem_per_img = []
        for idx in range(len(test_loader.dataset)):
            _, tgt = test_loader.dataset[idx]
            gt_bin = tgt["masks"][0].numpy().astype(np.uint8) if tgt["masks"].shape[0] > 0 else np.zeros(shape[1:], dtype=np.uint8)
            sb = sem_pet_masks[idx]
            inter = int(np.logical_and(sb == 1, gt_bin == 1).sum())
            union = int(np.logical_or(sb == 1, gt_bin == 1).sum())
            sem_inter += inter
            sem_union += union
            sem_per_img.append(inter / max(union, 1))

        comp_df = pd.DataFrame([
            {
                "model": "Semantic Segmentation — U-Net (ResNet-34)",
                "test_images": len(test_loader.dataset),
                "pet_iou_global": sem_inter / max(sem_union, 1),
                "pet_iou_mean_per_image": float(np.mean(sem_per_img)),
                "pet_iou_std_per_image": float(np.std(sem_per_img)),
            },
            {
                "model": "Instance Segmentation — Mask R-CNN (ResNet-50 FPN v2)",
                "test_images": len(test_loader.dataset),
                "pet_iou_global": test_res["pet_iou_global"],
                "pet_iou_mean_per_image": test_res["pet_iou_mean_per_image"],
                "pet_iou_std_per_image": float(np.std(test_res["per_img_pet_ious"])),
            },
        ])
        comp_df.to_csv("results/tables/m2_pet_iou_comparison.csv", index=False)
        print("\n=== DIRECT PET-CLASS IoU COMPARISON (IDENTICAL TEST SET) ===")
        print(comp_df.to_string(index=False))

    sample_indices = [0, 150, 500, 1200, 2100, 3000]
    sample_indices = [i for i in sample_indices if i < len(test_loader.dataset)]
    save_semantic_vs_instance_figure(model, test_loader.dataset, sem_pet_masks, sample_indices, device)

    print("\n================ TABLE 2.3: INSTANCE SEGMENTATION ================")
    print(df[["setting_id", "lr", "epochs", "val_box_ap_50", "val_mask_ap_50_95", "is_chosen", "test_box_ap_50", "test_box_ap_50_95", "test_mask_ap_50", "test_mask_ap_50_95", "test_pet_iou"]].to_string(index=False))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Milestone 2 Task 3: Instance Segmentation (Mask R-CNN)")
    parser.add_argument("--data-dir", type=str, default="/content/data")
    parser.add_argument("--splits-path", type=str, default="features/splits.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_task3_instance_seg(
        data_dir=args.data_dir,
        splits_path=args.splits_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
