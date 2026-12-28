"""
Unit tests for Milestone 2 modules (offline/CPU-friendly, no dataset download required).
Verifies:
  - Trimap remapping & nearest-neighbour resize integrity
  - Pet instance mask & tight bounding box extraction (pet-only policy + edge cases)
  - Streaming semantic IoU & pixel accuracy math
  - Classifier architecture creation, freeze policies, and output shapes (ResNet-50, Swin-Tiny, ConvNeXt-Tiny)
  - Random search HP sampler determinism & bounds
  - U-Net semantic segmentation & Mask R-CNN forward shapes
  - Zero-leakage split loader guard
"""

import json
import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from src.m2_datasets import (
    count_parameters,
    extract_pet_instance_from_trimap,
    get_classification_transforms,
    load_splits,
    remap_trimap_mask,
)
from src.m2_classifiers import build_classifier
from src.m2_hp_tuning import sample_random_hp_configs
from src.m2_semantic_seg import (
    build_semantic_unet,
    compute_segmentation_metrics_from_cm,
    update_confusion_matrix,
)
from src.m2_instance_seg import build_mask_rcnn, combine_instance_masks_to_pet_mask


def test_remap_trimap_mask_valid_and_invalid():
    raw = np.array([[1, 2, 3], [3, 1, 2]], dtype=np.uint8)
    remapped = remap_trimap_mask(raw)
    assert remapped.dtype == np.int64
    assert np.array_equal(remapped, np.array([[0, 1, 2], [2, 0, 1]]))

    with pytest.raises(ValueError):
        remap_trimap_mask(np.array([[0, 1, 2]], dtype=np.uint8))


def test_nearest_neighbour_mask_resize_preserves_labels():
    raw = np.full((100, 140), 2, dtype=np.uint8)  # background
    raw[20:80, 30:110] = 3  # border
    raw[30:70, 40:100] = 1  # pet
    pil_mask = Image.fromarray(raw, mode="L")
    resized = TF.resize(pil_mask, [256, 256], interpolation=InterpolationMode.NEAREST)
    arr = np.array(resized)
    assert arr.shape == (256, 256)
    assert set(np.unique(arr)).issubset({1, 2, 3})
    remapped = remap_trimap_mask(arr)
    assert set(np.unique(remapped)) == {0, 1, 2}


def test_extract_pet_instance_pet_only_vs_merged():
    raw = np.full((64, 64), 2, dtype=np.uint8)
    raw[10:50, 15:45] = 3  # border
    raw[14:46, 20:40] = 1  # pet

    # Pet only (default policy)
    bin_pet, box_pet = extract_pet_instance_from_trimap(raw, merge_border=False)
    assert bin_pet.shape == (64, 64)
    assert bin_pet.dtype == np.uint8
    assert bin_pet.sum() == (46 - 14) * (40 - 20)
    assert box_pet == [20.0, 14.0, 39.0, 45.0]

    # Merged pet + border
    bin_merged, box_merged = extract_pet_instance_from_trimap(raw, merge_border=True)
    assert bin_merged.sum() == (50 - 10) * (45 - 15)
    assert box_merged == [15.0, 10.0, 44.0, 49.0]

    # Empty/degenerate mask
    empty = np.full((32, 32), 2, dtype=np.uint8)
    _, box_none = extract_pet_instance_from_trimap(empty, merge_border=False)
    assert box_none is None


def test_segmentation_iou_and_pixel_accuracy_math():
    # Exact analytic test:
    # True:  [0, 0, 1, 1, 2, 2]
    # Pred:  [0, 1, 1, 1, 2, 0]
    # Class 0 (pet):        TP=1, FP=1, FN=1 -> IoU = 1/3
    # Class 1 (background): TP=2, FP=1, FN=0 -> IoU = 2/3
    # Class 2 (border):     TP=1, FP=0, FN=1 -> IoU = 1/2
    # Pixel Acc = 4/6 = 2/3, Mean IoU = (1/3 + 2/3 + 1/2)/3 = 0.5
    targets = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    preds = np.array([0, 1, 1, 1, 2, 0], dtype=np.int64)
    cm = np.zeros((3, 3), dtype=np.int64)
    update_confusion_matrix(cm, preds, targets, num_classes=3)
    metrics = compute_segmentation_metrics_from_cm(cm)

    assert np.isclose(metrics["iou_pet"], 1.0 / 3.0)
    assert np.isclose(metrics["iou_background"], 2.0 / 3.0)
    assert np.isclose(metrics["iou_border"], 0.5)
    assert np.isclose(metrics["mean_iou"], 0.5)
    assert np.isclose(metrics["pixel_accuracy"], 4.0 / 6.0)


@pytest.mark.parametrize("arch_key", ["resnet50", "swin_tiny", "convnext_tiny"])
def test_classifier_build_freeze_policy_and_shape(arch_key):
    m0, _ = build_classifier(arch_key, num_classes=37, pretrained=False, num_frozen_stages=0)
    m1, _ = build_classifier(arch_key, num_classes=37, pretrained=False, num_frozen_stages=1)
    m2, _ = build_classifier(arch_key, num_classes=37, pretrained=False, num_frozen_stages=2)

    p0 = count_parameters(m0)
    p1 = count_parameters(m1)
    p2 = count_parameters(m2)

    assert p0["trainable_params"] == p0["total_params"]
    assert p1["trainable_params"] < p0["trainable_params"]
    assert p2["trainable_params"] < p1["trainable_params"]
    assert p2["trainable_params"] > 0

    m2.eval()
    with torch.no_grad():
        out = m2(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 37)


def test_classification_transforms_all_strengths():
    img = Image.fromarray(np.random.randint(0, 255, (180, 220, 3), dtype=np.uint8))
    for strength in ("light", "medium", "strong"):
        tf = get_classification_transforms(is_train=True, image_size=224, aug_strength=strength)
        t = tf(img)
        assert t.shape == (3, 224, 224)
    tf_eval = get_classification_transforms(is_train=False, image_size=224)
    assert tf_eval(img).shape == (3, 224, 224)


def test_random_hp_sampler_determinism_and_bounds():
    c1 = sample_random_hp_configs(n_trials=20, seed=42)
    c2 = sample_random_hp_configs(n_trials=20, seed=42)
    assert c1 == c2
    assert len(c1) == 20
    required_keys = {
        "learning_rate", "weight_decay", "batch_size", "dropout",
        "label_smoothing", "aug_strength", "num_frozen_stages",
    }
    assert required_keys.issubset(c1[0].keys())
    with pytest.raises(ValueError):
        sample_random_hp_configs(n_trials=31, seed=42)


def test_semantic_unet_forward_shape():
    model = build_semantic_unet(encoder_name="resnet34", encoder_weights=None, num_classes=3)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 256, 256))
    assert out.shape == (2, 3, 256, 256)


def test_mask_rcnn_build_and_combine_masks():
    model = build_mask_rcnn(num_classes=2, pretrained=False, trainable_backbone_layers=3)
    model.eval()
    with torch.no_grad():
        outputs = model([torch.rand(3, 128, 128)])
    assert len(outputs) == 1
    assert {"boxes", "labels", "scores", "masks"}.issubset(outputs[0].keys())

    dummy_pred = {
        "scores": torch.tensor([0.9, 0.2]),
        "masks": torch.zeros((2, 1, 64, 64), dtype=torch.float32),
    }
    dummy_pred["masks"][0, 0, 10:30, 10:30] = 0.85
    combined = combine_instance_masks_to_pet_mask(dummy_pred, height=64, width=64, score_thresh=0.5)
    assert combined.shape == (64, 64)
    assert combined.sum() == 20 * 20


def test_load_splits_detects_leakage(tmp_path):
    bad_splits = {
        "train_indices": [0, 1, 2],
        "val_indices": [2, 3, 4],
        "test_indices": [0, 1],
    }
    p = tmp_path / "bad_splits.json"
    p.write_text(json.dumps(bad_splits), encoding="utf-8")
    with pytest.raises(AssertionError):
        load_splits(str(p))
