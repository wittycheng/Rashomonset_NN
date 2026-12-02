"""Accuracy of a trained ensemble on the train, validation and test splits."""

from __future__ import annotations

import os
from typing import Dict, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..models.base import ConceptEnsemble
from ..training.engine import run_epoch
from ..training.losses import LossConfig
from ..training.trainer import split_into_folds
from ..utils import Logger


def evaluate_accuracy(model: ConceptEnsemble, train_loader: DataLoader, val_loader: DataLoader,
                      test_loader: DataLoader, loss_config: LossConfig, device: torch.device,
                      output_dir: str, folds: int = 3) -> Dict:
    """Measure class, concept and ensemble accuracy and write the result tables.

    Train and validation splits are evaluated once. The test split is divided
    into ``folds`` disjoint random subsets (the same ones the trainer uses);
    the mean over folds is reported together with the sample standard deviation
    across folds as an error bar.

    Files written to ``output_dir``:

    * ``dataset_accuracy.txt`` - human-readable report
    * ``accuracy_label.csv`` / ``accuracy_concept.csv`` - one row per member,
      columns ``train``, ``eval``, ``test`` (percent)
    * ``accuracy_ensemble.csv`` - ensemble accuracy per split
    * ``accuracy_*_std.csv`` - standard deviation of the test numbers over folds

    Returns the same numbers as a dict.
    """
    os.makedirs(output_dir, exist_ok=True)
    n = model.num_models
    logger = Logger(os.path.join(output_dir, "dataset_accuracy.txt"))

    train_metrics = run_epoch(model, train_loader, loss_config, device)
    logger.write("=== TRAIN ===")
    logger.write(f"Ensemble accuracy: {train_metrics.ensemble_acc:.4f}")
    logger.write(f"Label accuracy per member: {train_metrics.class_acc}")
    logger.write(f"Concept accuracy per member: {train_metrics.concept_acc}")

    val_metrics = run_epoch(model, val_loader, loss_config, device)
    logger.write("\n=== EVAL (validation) ===")
    logger.write(f"Ensemble accuracy: {val_metrics.ensemble_acc:.4f}")
    logger.write(f"Label accuracy per member: {val_metrics.class_acc}")
    logger.write(f"Concept accuracy per member: {val_metrics.concept_acc}")

    logger.write(f"\n=== TEST ({folds} folds) ===")
    fold_metrics = []
    for k, fold_loader in enumerate(split_into_folds(test_loader, folds), start=1):
        metrics = run_epoch(model, fold_loader, loss_config, device)
        fold_metrics.append(metrics)
        logger.write(f"Fold {k}: ensemble {metrics.ensemble_acc:.4f}, "
                     f"label {metrics.class_acc}, concept {metrics.concept_acc}")

    def _std(values: Sequence, axis=None):
        return np.std(values, axis=axis, ddof=1) if len(fold_metrics) > 1 else np.zeros_like(np.mean(values, axis=axis))

    label = np.array([m.class_acc for m in fold_metrics])        # [folds, members]
    concept = np.array([m.concept_acc for m in fold_metrics])
    ensemble = np.array([m.ensemble_acc for m in fold_metrics])  # [folds]
    label_mean, label_std = label.mean(axis=0), _std(label, axis=0)
    concept_mean, concept_std = concept.mean(axis=0), _std(concept, axis=0)
    ensemble_mean, ensemble_std = float(ensemble.mean()), float(_std(ensemble))

    members = [str(i) for i in range(n)]
    tables = {
        "accuracy_label.csv": pd.DataFrame({
            "model_id": members, "train": train_metrics.class_acc,
            "eval": val_metrics.class_acc, "test": label_mean.tolist()}),
        "accuracy_concept.csv": pd.DataFrame({
            "model_id": members, "train": train_metrics.concept_acc,
            "eval": val_metrics.concept_acc, "test": concept_mean.tolist()}),
        "accuracy_ensemble.csv": pd.DataFrame({
            "dataset": ["train", "eval", "test"],
            "ensemble_accuracy": [train_metrics.ensemble_acc, val_metrics.ensemble_acc, ensemble_mean]}),
        "accuracy_label_std.csv": pd.DataFrame({"model_id": members, "test_std": label_std.tolist()}),
        "accuracy_concept_std.csv": pd.DataFrame({"model_id": members, "test_std": concept_std.tolist()}),
        "accuracy_ensemble_std.csv": pd.DataFrame({"dataset": ["test"], "ensemble_std": [ensemble_std]}),
    }
    for filename, table in tables.items():
        table.to_csv(os.path.join(output_dir, filename), index=False)

    logger.write("\n=== SUMMARY ===")
    logger.write(f"Train: ensemble {train_metrics.ensemble_acc:.4f}, "
                 f"label {np.mean(train_metrics.class_acc):.4f}, concept {np.mean(train_metrics.concept_acc):.4f}")
    logger.write(f"Eval:  ensemble {val_metrics.ensemble_acc:.4f}, "
                 f"label {np.mean(val_metrics.class_acc):.4f}, concept {np.mean(val_metrics.concept_acc):.4f}")
    logger.write(f"Test:  ensemble {ensemble_mean:.4f} ± {ensemble_std:.4f}, "
                 f"label {label_mean.mean():.4f} ± {label_std.mean():.4f}, "
                 f"concept {concept_mean.mean():.4f} ± {concept_std.mean():.4f}")
    for i in range(n):
        logger.write(f"  Member {i}: label {label_mean[i]:.4f} ± {label_std[i]:.4f}, "
                     f"concept {concept_mean[i]:.4f} ± {concept_std[i]:.4f}")
    logger.write(f"Tables written to {output_dir}: {', '.join(tables)}")
    logger.close()

    return {
        "train": {"ensemble": train_metrics.ensemble_acc, "label": train_metrics.class_acc,
                  "concept": train_metrics.concept_acc},
        "eval": {"ensemble": val_metrics.ensemble_acc, "label": val_metrics.class_acc,
                 "concept": val_metrics.concept_acc},
        "test": {"ensemble": ensemble_mean, "ensemble_std": ensemble_std,
                 "label": label_mean.tolist(), "label_std": label_std.tolist(),
                 "concept": concept_mean.tolist(), "concept_std": concept_std.tolist()},
    }
