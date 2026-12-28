"""
Milestone 2 Datasets, Transforms, Splits Loading, and Shared Utilities.

Strict leakage-free protocol:
- Always loads locked Milestone 1 splits from `features/splits.json`.
- Never alters split indices.
- Uses global seed 42 across random, numpy, and PyTorch.
"""

from __future__ import annotations

import json
import os
import platform
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from torchvision import transforms as T


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Oxford-IIIT Pet raw trimap values: 1=pet, 2=background, 3=border
# Remapped cleanly to 0-indexed class IDs for PyTorch CrossEntropyLoss:
#   0 = pet, 1 = background, 2 = border
TRIMAP_CLASS_NAMES = ["pet", "background", "border"]


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_splits(splits_path: str = "features/splits.json") -> Dict[str, Any]:
    """Load the locked Milestone 1 dataset splits and verify zero leakage."""
    if not os.path.exists(splits_path):
        raise FileNotFoundError(
            f"Locked Milestone 1 splits not found at '{splits_path}'. "
            "Do NOT regenerate splits; copy or mount features/splits.json from Milestone 1."
        )
    with open(splits_path, "r", encoding="utf-8") as fp:
        splits = json.load(fp)

    train_set = set(splits["train_indices"])
    val_set = set(splits["val_indices"])
    assert len(train_set.intersection(val_set)) == 0, "TRAIN/VAL index overlap detected!"
    return splits


def get_hardware_info() -> str:
    """Return a concise hardware string for cost reporting."""
    cpu = platform.processor() or platform.machine() or "CPU"
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        return f"CPU: {cpu} | GPU: {gpu} ({vram_gb:.1f} GB)"
    return f"CPU: {cpu} | GPU: None"


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count total, trainable, and frozen parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "frozen_params": int(total - trainable),
    }


def get_file_size_mb(path: str) -> float:
    """Return file size on disk in megabytes."""
    if not os.path.exists(path):
        return 0.0
    return float(os.path.getsize(path) / (1024 ** 2))


def remap_trimap_mask(raw_mask: np.ndarray) -> np.ndarray:
    """
    Remap raw Oxford-IIIT Pet trimap values {1: pet, 2: background, 3: border}
    to 0-indexed class IDs {0: pet, 1: background, 2: border}.
    """
    remapped = np.asarray(raw_mask, dtype=np.int64) - 1
    if remapped.min() < 0 or remapped.max() > 2:
        raise ValueError(
            f"Unexpected trimap values after remapping: min={remapped.min()}, max={remapped.max()}. "
            "Expected raw values in {1, 2, 3}."
        )
    return remapped


def extract_pet_instance_from_trimap(
    raw_mask: np.ndarray,
    merge_border: bool = False,
) -> Tuple[np.ndarray, Optional[List[float]]]:
    """
    Build single-class binary pet instance mask and tight bounding box from trimap.

    Policy (default `merge_border=False`):
        - Pet pixels only: `raw_mask == 1`.
        - Clean 1-to-1 correspondence with semantic segmentation's pet class (class 0).
    If `merge_border=True`:
        - Pet + border pixels: `(raw_mask == 1) | (raw_mask == 3)`.

    Returns:
        binary_mask: uint8 array of shape (H, W) with values in {0, 1}.
        box: [x_min, y_min, x_max, y_max] in float32, or None if degenerate.
    """
    raw = np.asarray(raw_mask)
    if merge_border:
        binary = ((raw == 1) | (raw == 3)).astype(np.uint8)
    else:
        binary = (raw == 1).astype(np.uint8)

    ys, xs = np.where(binary > 0)
    if len(xs) == 0 or len(ys) == 0:
        return binary, None

    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())

    # Torchvision Mask R-CNN requires strictly positive box width and height
    if x_max <= x_min or y_max <= y_min:
        return binary, None

    return binary, [x_min, y_min, x_max, y_max]


# ---------------------------------------------------------------------------
# 1. Classification Transforms & Dataset (224x224, 37 Breeds)
# ---------------------------------------------------------------------------

def get_classification_transforms(
    is_train: bool,
    image_size: int = 224,
    aug_strength: str = "medium",
) -> T.Compose:
    """
    Return deterministic eval transforms or configurable training augmentations.

    aug_strength:
        - 'light': RandomResizedCrop(0.85..1.0) + RandomHorizontalFlip
        - 'medium': RandomResizedCrop(0.75..1.0) + RandomHorizontalFlip + ColorJitter(0.2) + RandomRotation(15)
        - 'strong': RandomResizedCrop(0.65..1.0) + RandomHorizontalFlip + ColorJitter(0.3) + RandAugment(2, 9)
    """
    if not is_train:
        return T.Compose([
            T.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    if aug_strength == "light":
        aug_ops = [
            T.RandomResizedCrop(image_size, scale=(0.85, 1.0), interpolation=InterpolationMode.BILINEAR),
            T.RandomHorizontalFlip(p=0.5),
        ]
    elif aug_strength == "medium":
        aug_ops = [
            T.RandomResizedCrop(image_size, scale=(0.75, 1.0), interpolation=InterpolationMode.BILINEAR),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            T.RandomRotation(degrees=15),
        ]
    elif aug_strength == "strong":
        aug_ops = [
            T.RandomResizedCrop(image_size, scale=(0.65, 1.0), interpolation=InterpolationMode.BILINEAR),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.08),
            T.RandAugment(num_ops=2, magnitude=9),
        ]
    else:
        raise ValueError(f"Unknown aug_strength: '{aug_strength}'. Expected 'light', 'medium', or 'strong'.")

    return T.Compose(aug_ops + [
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class PetClassificationDataset(Dataset):
    """Subset wrapper over OxfordIIITPet using locked Milestone 1 indices."""

    def __init__(
        self,
        base_dataset: OxfordIIITPet,
        indices: List[int],
        transform: Callable,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, label = self.base_dataset[self.indices[idx]]
        img = img.convert("RGB")
        return self.transform(img), int(label)


def build_classification_loaders(
    data_dir: str = "/content/data",
    splits_path: str = "features/splits.json",
    batch_size: int = 32,
    aug_strength: str = "medium",
    num_workers: int = 2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Build TRAIN, VAL, TEST DataLoaders for 224x224 37-breed classification."""
    splits = load_splits(splits_path)

    trainval_ds = OxfordIIITPet(root=data_dir, split="trainval", target_types="category", download=True)
    test_ds = OxfordIIITPet(root=data_dir, split="test", target_types="category", download=True)

    train_tf = get_classification_transforms(is_train=True, image_size=224, aug_strength=aug_strength)
    eval_tf = get_classification_transforms(is_train=False, image_size=224)

    train_set = PetClassificationDataset(trainval_ds, splits["train_indices"], train_tf)
    val_set = PetClassificationDataset(trainval_ds, splits["val_indices"], eval_tf)
    test_set = PetClassificationDataset(test_ds, splits["test_indices"], eval_tf)

    g = torch.Generator()
    g.manual_seed(seed)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        generator=g,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader, splits


# ---------------------------------------------------------------------------
# 2. Semantic Segmentation Dataset (256x256, Nearest-Neighbour Masks)
# ---------------------------------------------------------------------------

class PetSemanticSegDataset(Dataset):
    """
    Oxford-IIIT Pet semantic segmentation dataset.
    - Resizes RGB images to 256x256 with bilinear interpolation.
    - Resizes trimap masks to 256x256 with NEAREST-NEIGHBOUR interpolation.
    - Remaps raw {1, 2, 3} -> {0: pet, 1: background, 2: border}.
    """

    def __init__(
        self,
        base_dataset: OxfordIIITPet,
        indices: List[int],
        image_size: int = 256,
        is_train: bool = False,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.image_size = image_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img, raw_mask = self.base_dataset[self.indices[idx]]
        img = img.convert("RGB")

        # Resize image (bilinear) and mask (NEAREST ONLY to preserve integer labels)
        img = TF.resize(img, [self.image_size, self.image_size], interpolation=InterpolationMode.BILINEAR)
        raw_mask = TF.resize(raw_mask, [self.image_size, self.image_size], interpolation=InterpolationMode.NEAREST)

        # Joint spatial augmentation on TRAIN only
        if self.is_train and random.random() < 0.5:
            img = TF.hflip(img)
            raw_mask = TF.hflip(raw_mask)

        img_tensor = TF.normalize(TF.to_tensor(img), mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))
        mask_np = remap_trimap_mask(np.array(raw_mask, dtype=np.int64))
        mask_tensor = torch.from_numpy(mask_np).long()
        return img_tensor, mask_tensor


def build_semantic_seg_loaders(
    data_dir: str = "/content/data",
    splits_path: str = "features/splits.json",
    batch_size: int = 16,
    image_size: int = 256,
    num_workers: int = 2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Build TRAIN, VAL, TEST DataLoaders for 256x256 3-class trimap segmentation."""
    splits = load_splits(splits_path)

    trainval_ds = OxfordIIITPet(root=data_dir, split="trainval", target_types="segmentation", download=True)
    test_ds = OxfordIIITPet(root=data_dir, split="test", target_types="segmentation", download=True)

    train_set = PetSemanticSegDataset(trainval_ds, splits["train_indices"], image_size=image_size, is_train=True)
    val_set = PetSemanticSegDataset(trainval_ds, splits["val_indices"], image_size=image_size, is_train=False)
    test_set = PetSemanticSegDataset(test_ds, splits["test_indices"], image_size=image_size, is_train=False)

    g = torch.Generator()
    g.manual_seed(seed)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin, generator=g)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader, splits


# ---------------------------------------------------------------------------
# 3. Instance Segmentation Dataset (Mask R-CNN, Single Class: 1=pet)
# ---------------------------------------------------------------------------

class PetInstanceSegDataset(Dataset):
    """
    Oxford-IIIT Pet instance segmentation dataset for torchvision Mask R-CNN.

    Target format per image:
        - boxes: FloatTensor[N, 4] in [x_min, y_min, x_max, y_max]
        - labels: Int64Tensor[N] (all 1 = pet; 0 is reserved for background)
        - masks: UInt8Tensor[N, H, W] (binary pet mask; pet pixels only, border excluded)
        - image_id: Int64Tensor[1]
        - area: FloatTensor[N]
        - iscrowd: Int64Tensor[N]

    Images and masks are resized to `image_size` (default 256x256) so Mask R-CNN
    pet-class masks align pixel-for-pixel with Semantic Segmentation on TEST.
    """

    def __init__(
        self,
        base_dataset: OxfordIIITPet,
        indices: List[int],
        image_size: int = 256,
        is_train: bool = False,
        merge_border: bool = False,
    ) -> None:
        self.base_dataset = base_dataset
        self.indices = list(indices)
        self.image_size = image_size
        self.is_train = is_train
        self.merge_border = merge_border

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img, raw_mask = self.base_dataset[self.indices[idx]]
        img = img.convert("RGB")

        if self.image_size is not None:
            img = TF.resize(img, [self.image_size, self.image_size], interpolation=InterpolationMode.BILINEAR)
            raw_mask = TF.resize(raw_mask, [self.image_size, self.image_size], interpolation=InterpolationMode.NEAREST)

        if self.is_train and random.random() < 0.5:
            img = TF.hflip(img)
            raw_mask = TF.hflip(raw_mask)

        img_tensor = TF.to_tensor(img)  # Mask R-CNN does its own internal normalization on [0, 1] tensors
        binary_mask, box = extract_pet_instance_from_trimap(
            np.array(raw_mask, dtype=np.int64),
            merge_border=self.merge_border,
        )

        h, w = binary_mask.shape
        if box is None:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, h, w), dtype=torch.uint8)
            area = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor([box], dtype=torch.float32)
            labels = torch.tensor([1], dtype=torch.int64)
            masks = torch.from_numpy(binary_mask[None, :, :]).to(torch.uint8)
            area = torch.tensor([(box[2] - box[0]) * (box[3] - box[1])], dtype=torch.float32)
            iscrowd = torch.tensor([0], dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": area,
            "iscrowd": iscrowd,
        }
        return img_tensor, target


def detection_collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]):
    """Custom collate function returning (list_of_images, list_of_targets) for Mask R-CNN."""
    return tuple(zip(*batch))


def build_instance_seg_loaders(
    data_dir: str = "/content/data",
    splits_path: str = "features/splits.json",
    batch_size: int = 8,
    image_size: int = 256,
    merge_border: bool = False,
    num_workers: int = 2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """Build TRAIN, VAL, TEST DataLoaders for single-class pet Mask R-CNN."""
    splits = load_splits(splits_path)

    trainval_ds = OxfordIIITPet(root=data_dir, split="trainval", target_types="segmentation", download=True)
    test_ds = OxfordIIITPet(root=data_dir, split="test", target_types="segmentation", download=True)

    train_set = PetInstanceSegDataset(
        trainval_ds, splits["train_indices"], image_size=image_size, is_train=True, merge_border=merge_border
    )
    val_set = PetInstanceSegDataset(
        trainval_ds, splits["val_indices"], image_size=image_size, is_train=False, merge_border=merge_border
    )
    test_set = PetInstanceSegDataset(
        test_ds, splits["test_indices"], image_size=image_size, is_train=False, merge_border=merge_border
    )

    g = torch.Generator()
    g.manual_seed(seed)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        collate_fn=detection_collate_fn,
        generator=g,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        collate_fn=detection_collate_fn,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        collate_fn=detection_collate_fn,
    )
    return train_loader, val_loader, test_loader, splits
