"""
Milestone 2 — Task 1b: Random Search Hyper-Parameter Tuning (Best Classifier Only).

Protocol:
  - Loads the single best classifier on VAL from Task 1 (`results/m2_history/task1_winner.json`).
  - Tunes 7 hyper-parameters (>= 5 required):
      1. learning_rate      (log-uniform in [3e-5, 1e-3])
      2. weight_decay       (log-uniform in [1e-5, 1e-1])
      3. batch_size         in {16, 32, 64}
      4. dropout            in {0.0, 0.1, 0.2, 0.3}
      5. label_smoothing    in {0.0, 0.05, 0.1, 0.15}
      6. aug_strength       in {"light", "medium", "strong"}
      7. num_frozen_stages  in {0, 1, 2}
  - Random search of at most 30 trials on VAL (default 20; configurable up to 30).
  - Resumable via `results/tables/table_2_4_hp_tuning.csv`.
  - Evaluates the single chosen VAL winner ONCE on TEST.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.m2_classifiers import (
    MODEL_REGISTRY,
    build_classifier,
    evaluate_classifier,
    save_confusion_matrix_plot,
    train_classifier_trial,
)
from src.m2_datasets import (
    build_classification_loaders,
    get_file_size_mb,
    get_hardware_info,
    set_global_seed,
)


def sample_random_hp_configs(n_trials: int = 20, seed: int = 42) -> List[Dict[str, Any]]:
    """Deterministically sample `n_trials` (<= 30) random hyper-parameter configs."""
    if n_trials < 1 or n_trials > 30:
        raise ValueError(f"n_trials must be in [1, 30], got {n_trials}.")

    rng = np.random.default_rng(seed)
    configs: List[Dict[str, Any]] = []
    for i in range(1, n_trials + 1):
        lr = float(10.0 ** rng.uniform(np.log10(3e-5), np.log10(1e-3)))
        wd = float(10.0 ** rng.uniform(np.log10(1e-5), np.log10(1e-1)))
        batch_size = int(rng.choice([16, 32, 64]))
        dropout = float(rng.choice([0.0, 0.1, 0.2, 0.3]))
        label_smoothing = float(rng.choice([0.0, 0.05, 0.1, 0.15]))
        aug_strength = str(rng.choice(["light", "medium", "strong"]))
        num_frozen_stages = int(rng.choice([0, 1, 2]))

        configs.append({
            "trial_id": i,
            "learning_rate": round(lr, 7),
            "weight_decay": round(wd, 7),
            "batch_size": batch_size,
            "dropout": dropout,
            "label_smoothing": label_smoothing,
            "aug_strength": aug_strength,
            "num_frozen_stages": num_frozen_stages,
        })
    return configs


def run_task1b_hp_tuning(
    data_dir: str = "/content/data",
    splits_path: str = "features/splits.json",
    arch_key: Optional[str] = None,
    n_trials: int = 20,
    max_epochs: int = 12,
    patience: int = 3,
    num_workers: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    """Run random search HP tuning on the Task 1 VAL winner and evaluate best once on TEST."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = get_hardware_info()

    if arch_key is None:
        winner_path = "results/m2_history/task1_winner.json"
        if not os.path.exists(winner_path):
            raise FileNotFoundError(
                f"Task 1 winner metadata not found at '{winner_path}'. Run src.m2_classifiers first or pass --arch."
            )
        with open(winner_path, "r", encoding="utf-8") as fp:
            arch_key = json.load(fp)["best_arch_key"]

    display_name = MODEL_REGISTRY[arch_key]["display_name"]
    print(f"=== Milestone 2 Task 1b: Random Search HP Tuning on {display_name} ({n_trials} trials) | {hw} ===")

    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)
    os.makedirs("results/m2_history", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    configs = sample_random_hp_configs(n_trials=n_trials, seed=seed)
    csv_path = "results/tables/table_2_4_hp_tuning.csv"

    if os.path.exists(csv_path):
        existing_df = pd.read_csv(csv_path)
        rows = existing_df.to_dict(orient="records")
        done_ids = {int(r["trial_id"]) for r in rows}
    else:
        rows = []
        done_ids = set()

    # Cache DataLoaders by (batch_size, aug_strength) to avoid re-instantiating datasets repeatedly
    loader_cache: Dict[tuple, tuple] = {}

    def get_loaders(bs: int, aug: str):
        key = (bs, aug)
        if key not in loader_cache:
            loader_cache[key] = build_classification_loaders(
                data_dir=data_dir,
                splits_path=splits_path,
                batch_size=bs,
                aug_strength=aug,
                num_workers=num_workers,
                seed=seed,
            )
        return loader_cache[key]

    best_overall_val = max((float(r["val_accuracy"]) for r in rows), default=-1.0)
    best_ckpt_path = "checkpoints/m2_hp_tuned_best.pt"
    best_hist_path = "results/m2_history/hp_tuned_best_history.json"

    for cfg in configs:
        tid = cfg["trial_id"]
        if tid in done_ids:
            print(f"  Skipping completed HP trial {tid}/{n_trials}.")
            continue

        print(
            f"\n--- HP Trial {tid:02d}/{n_trials:02d} | lr={cfg['learning_rate']:.2e}, wd={cfg['weight_decay']:.2e}, "
            f"bs={cfg['batch_size']}, drop={cfg['dropout']}, ls={cfg['label_smoothing']}, "
            f"aug={cfg['aug_strength']}, frozen={cfg['num_frozen_stages']} ---"
        )
        train_loader, val_loader, _, _ = get_loaders(cfg["batch_size"], cfg["aug_strength"])

        trial_ckpt = f"checkpoints/m2_hp_trial_{tid:02d}.pt"
        res = train_classifier_trial(
            arch_key=arch_key,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
            drop_rate=cfg["dropout"],
            label_smoothing=cfg["label_smoothing"],
            num_frozen_stages=cfg["num_frozen_stages"],
            max_epochs=max_epochs,
            patience=patience,
            checkpoint_path=trial_ckpt,
            seed=seed + tid,
        )

        # Keep disk usage lean on Google Drive: only retain the current global best checkpoint
        if res["best_val_acc"] > best_overall_val:
            best_overall_val = res["best_val_acc"]
            torch.save(res["best_state"], best_ckpt_path)
            with open(best_hist_path, "w", encoding="utf-8") as fp:
                json.dump(res["history"], fp, indent=2)
        if os.path.exists(trial_ckpt):
            os.remove(trial_ckpt)

        rows.append({
            "trial_id": tid,
            "arch_key": arch_key,
            "model": display_name,
            "learning_rate": cfg["learning_rate"],
            "weight_decay": cfg["weight_decay"],
            "batch_size": cfg["batch_size"],
            "dropout": cfg["dropout"],
            "label_smoothing": cfg["label_smoothing"],
            "aug_strength": cfg["aug_strength"],
            "num_frozen_stages": cfg["num_frozen_stages"],
            "best_epoch": res["best_epoch"],
            "epochs_run": res["epochs_run"],
            "val_accuracy": res["best_val_acc"],
            "val_macro_f1": res["best_val_f1"],
            "train_time_sec": res["train_time_sec"],
            "total_params": res["total_params"],
            "trainable_params": res["trainable_params"],
            "is_chosen": False,
            "test_accuracy_once": np.nan,
            "test_macro_f1_once": np.nan,
            "inference_ms_per_image": np.nan,
            "model_size_mb": np.nan,
        })
        pd.DataFrame(rows).sort_values("trial_id").to_csv(csv_path, index=False)

    # Identify chosen setting on VAL and evaluate ONCE on TEST
    df = pd.read_csv(csv_path).sort_values("trial_id").reset_index(drop=True)
    best_idx = int(df["val_accuracy"].idxmax())
    best_row = df.loc[best_idx]

    _, _, test_loader, splits = get_loaders(int(best_row["batch_size"]), str(best_row["aug_strength"]))
    model, _ = build_classifier(
        arch_key=arch_key,
        num_classes=37,
        pretrained=False,
        drop_rate=float(best_row["dropout"]),
        num_frozen_stages=int(best_row["num_frozen_stages"]),
    )
    state = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)

    print(f"\n>>> Evaluating HP-tuned winner (Trial {int(best_row['trial_id'])}, VAL={best_row['val_accuracy']*100:.2f}%) ONCE on TEST...")
    test_res = evaluate_classifier(model, test_loader, nn.CrossEntropyLoss(), device)

    cm_path = "results/figures/cm_m2_hp_tuned_best.png"
    save_confusion_matrix_plot(
        test_res["y_true"],
        test_res["y_pred"],
        splits["class_names"],
        title=f"Tuned {display_name} (Trial {int(best_row['trial_id'])}) — TEST Confusion Matrix (Acc={test_res['accuracy']*100:.2f}%)",
        save_path=cm_path,
    )

    df["is_chosen"] = False
    df.loc[best_idx, "is_chosen"] = True
    df.loc[best_idx, "test_accuracy_once"] = float(test_res["accuracy"])
    df.loc[best_idx, "test_macro_f1_once"] = float(test_res["macro_f1"])
    df.loc[best_idx, "inference_ms_per_image"] = float(test_res["ms_per_image"])
    df.loc[best_idx, "model_size_mb"] = get_file_size_mb(best_ckpt_path)
    df.to_csv(csv_path, index=False)

    print("\n================ TABLE 2.4: HP TUNING WINNER ================")
    print(df.loc[[best_idx], ["trial_id", "learning_rate", "weight_decay", "batch_size", "dropout", "label_smoothing", "aug_strength", "num_frozen_stages", "val_accuracy", "test_accuracy_once", "test_macro_f1_once"]].to_string(index=False))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Milestone 2 Task 1b: Random Search HP Tuning")
    parser.add_argument("--data-dir", type=str, default="/content/data")
    parser.add_argument("--splits-path", type=str, default="features/splits.json")
    parser.add_argument("--arch", type=str, default=None, choices=["resnet50", "swin_tiny", "convnext_tiny"])
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_task1b_hp_tuning(
        data_dir=args.data_dir,
        splits_path=args.splits_path,
        arch_key=args.arch,
        n_trials=args.n_trials,
        max_epochs=args.max_epochs,
        patience=args.patience,
        num_workers=args.num_workers,
        seed=args.seed,
    )
