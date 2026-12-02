"""Load a finished training run and execute evaluation tasks on it."""

from __future__ import annotations

import json
import os
from argparse import Namespace
from typing import Dict, Iterable, Mapping, Optional

import torch

from ..config import DEFAULT_BACKBONE, resolve_data_dir
from ..data import build_dataloaders, get_dataset_spec
from ..models import build_model_from_args, load_weights
from ..training.trainer import BEST_MODEL_FILE, CONFIG_FILE, loss_config_from_args
from ..utils import get_device
from .accuracy import evaluate_accuracy
from .importance import evaluate_concept_importance
from .similarity import evaluate_similarity

TASKS = ("accuracy", "similarity", "shap")

# Used for run directories that have no config.json (runs made before this
# package existed) when an option is not given on the command line.
_LEGACY_DEFAULTS = {
    "vit_model_name": DEFAULT_BACKBONE,
    "expand_dim": 0,
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.1,
    "use_dora": False,
    "lambda_c_acc": 1.0,
    "alpha_min": 0.5,
    "alpha_max": 1.0,
    "n_attributes": None,
    "n_classes": None,
    "data_dir": None,
    "data_root": None,
}
_REQUIRED = ("exp", "dataname", "num_models")


def resolve_run_config(log_dir: str, overrides: Optional[Mapping[str, object]] = None) -> Namespace:
    """Combine a run's saved ``config.json`` with explicit overrides.

    Precedence: ``overrides`` entries that are not ``None`` > ``config.json`` >
    built-in defaults. Raises ``ValueError`` when the experiment type, dataset
    or ensemble size cannot be determined.
    """
    config: Dict[str, object] = dict(_LEGACY_DEFAULTS)
    config_path = os.path.join(log_dir, CONFIG_FILE)
    if os.path.isfile(config_path):
        with open(config_path) as handle:
            config.update(json.load(handle))
    config.update({k: v for k, v in (overrides or {}).items() if v is not None})
    config["log_dir"] = log_dir
    # Options that only matter while training must not affect how the model is rebuilt.
    config["gradient_checkpointing"] = False

    missing = [key for key in _REQUIRED if config.get(key) is None]
    if missing:
        raise ValueError(
            f"{config_path} not found or incomplete; please pass "
            + ", ".join(f"--{key}" for key in missing)
        )
    return Namespace(**config)


def evaluate_run(log_dir: str, tasks: Iterable[str] = TASKS,
                 overrides: Optional[Mapping[str, object]] = None, batch_size: int = 32,
                 folds: int = 3, shap_samples: int = 250, shap_nsamples: int = 250,
                 num_workers: int = 4, resolution: int = 224, device: Optional[str] = None,
                 checkpoint: Optional[str] = None, output_dir: Optional[str] = None) -> Dict[str, Dict]:
    """Evaluate the ensemble stored in ``log_dir``.

    Parameters
    ----------
    tasks:
        Any of ``"accuracy"``, ``"similarity"``, ``"shap"``.
    overrides:
        Run options that replace those in ``config.json`` (see
        :func:`resolve_run_config`), e.g. a new ``data_root`` after moving data.
    checkpoint:
        Weights file; defaults to ``<log_dir>/best_model.pth``.
    output_dir:
        Where result files go; defaults to ``log_dir``.

    Returns ``{task: result}`` with the dict each task function returns.
    """
    tasks = list(tasks)
    unknown = [t for t in tasks if t not in TASKS]
    if unknown:
        raise ValueError(f"Unknown task(s) {unknown}. Valid tasks: {TASKS}")

    args = resolve_run_config(log_dir, overrides)
    torch_device = get_device(device)
    output_dir = output_dir or log_dir

    spec = get_dataset_spec(args.dataname, args.n_attributes, args.n_classes)
    data_dir = resolve_data_dir(args.data_dir or spec.default_dir, args.data_root)
    train_loader, val_loader, test_loader = build_dataloaders(
        spec, data_dir, batch_size, num_workers=num_workers, resolution=resolution, augment_train=False,
    )

    model = build_model_from_args(args, spec.n_classes, spec.n_attributes)
    load_weights(model, checkpoint or os.path.join(log_dir, BEST_MODEL_FILE), map_location="cpu")
    model.to(torch_device).eval()

    results: Dict[str, Dict] = {}
    if "accuracy" in tasks:
        results["accuracy"] = evaluate_accuracy(
            model, train_loader, val_loader, test_loader,
            loss_config_from_args(args), torch_device, output_dir, folds=folds,
        )
    if "similarity" in tasks:
        results["similarity"] = evaluate_similarity(model, test_loader, torch_device, output_dir)
    if "shap" in tasks:
        results["shap"] = evaluate_concept_importance(
            model, test_loader, torch_device, output_dir,
            sample_size=shap_samples, nsamples=shap_nsamples,
        )
    return results
