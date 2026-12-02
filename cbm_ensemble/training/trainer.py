"""The training loop: data, model, optimisation, checkpoints and logging.

Files written to the run directory (``--log_dir``):

=========================  ====================================================
``config.json``            every option of the run; read back by ``cbm-eval``
``log.txt``                per-epoch metrics for the ensemble and each member
``best_model.pth``         weights of the best epoch (model selection on val)
``lora_<i>/``              LoRA runs only: member ``i`` as a standalone adapter
``checkpoint_*.pt[h]``     latest model/optimizer/scheduler state for ``--resume``
``epoch<N>_model.pth``     with ``--save_traj``: weights every 10 epochs
``summary.json``           best epoch and final metrics, written at the end
=========================  ====================================================
"""

from __future__ import annotations

import json
import os
import time
from statistics import mean, stdev
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from .. import __version__
from ..config import get_experiment, resolve_data_dir
from ..data import build_dataloaders, get_dataset_spec
from ..models import build_model_from_args
from ..models.base import ConceptEnsemble
from ..utils import Logger, get_device, set_seed
from .engine import EpochMetrics, run_epoch
from .losses import LossConfig

CONFIG_FILE = "config.json"
BEST_MODEL_FILE = "best_model.pth"
SUMMARY_FILE = "summary.json"


def loss_config_from_args(args) -> LossConfig:
    """Objective settings for a run, taken from its experiment preset and options."""
    return LossConfig(
        objective=get_experiment(args.exp).objective,
        lambda_c=args.lambda_c_acc,
        alpha_min=getattr(args, "alpha_min", 0.5),
        alpha_max=getattr(args, "alpha_max", 1.0),
        lambda_concept_l1=getattr(args, "lambda_concept_l1", 0.0),
        lambda_weight_l1=getattr(args, "lambda_weight_l1", 0.0),
    )


def split_into_folds(loader: DataLoader, folds: int, seed: int = 42) -> List[DataLoader]:
    """Partition a loader's dataset into ``folds`` disjoint random subsets.

    The partition depends only on the dataset size and ``seed``, so training
    and evaluation report statistics over the same folds. The spread across
    folds gives an error bar for test metrics.
    """
    dataset = loader.dataset
    n = len(dataset)
    sizes = [n // folds + (1 if i < n % folds else 0) for i in range(folds)]
    generator = torch.Generator().manual_seed(seed)
    subsets = random_split(dataset, sizes, generator=generator)
    return [
        DataLoader(subset, batch_size=loader.batch_size, shuffle=False,
                   num_workers=loader.num_workers, pin_memory=loader.pin_memory)
        for subset in subsets
    ]


def _mean_std(values: List[float]):
    return mean(values), (stdev(values) if len(values) > 1 else 0.0)


def _member_line(tag: str, index: int, m: EpochMetrics) -> str:
    line = (f"  [Child {index}] {tag:<5} | T-Loss: {m.member_loss[index]:.4f} "
            f"Y-Loss: {m.class_loss[index]:.4f} C-Loss: {m.concept_loss[index]:.4f} "
            f"C-Div: {m.diversity[index]:.4f} | C-Acc: {m.concept_acc[index]:.2f}% "
            f"Y-Acc: {m.class_acc[index]:.2f}%")
    for name, values in m.extras.items():
        line += f" {name}: {values[index]:.4f}"
    return line


def _average_folds(folds: List[EpochMetrics]) -> EpochMetrics:
    """Unweighted mean of per-fold metrics (used for the per-member test lines)."""
    n = len(folds[0].class_acc)

    def avg(attr):
        return [float(np.mean([getattr(f, attr)[i] for f in folds])) for i in range(n)]

    return EpochMetrics(
        loss=float(np.mean([f.loss for f in folds])),
        ensemble_acc=float(np.mean([f.ensemble_acc for f in folds])),
        member_loss=avg("member_loss"), class_loss=avg("class_loss"),
        concept_loss=avg("concept_loss"), diversity=avg("diversity"),
        class_acc=avg("class_acc"), concept_acc=avg("concept_acc"),
        extras={k: [float(np.mean([f.extras[k][i] for f in folds])) for i in range(n)]
                for k in folds[0].extras},
    )


def _init_wandb(args):
    """Start a Weights & Biases run when ``--wandb`` is set; return the module or ``None``."""
    if not getattr(args, "wandb", False):
        return None
    import wandb

    wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=f"{args.exp}_{args.dataname}_{args.num_models}models_lambda{args.lambda_c_acc}_seed{args.seed}",
        tags=[args.exp, args.dataname, f"models_{args.num_models}"] + list(args.wandb_tags or []),
        notes=args.wandb_notes,
        config=vars(args),
    )
    return wandb


def _wandb_metrics(phase: str, m: EpochMetrics) -> Dict[str, float]:
    out = {f"{phase}/total_loss": m.loss, f"{phase}/ensemble_accuracy": m.ensemble_acc}
    for i in range(len(m.class_acc)):
        out.update({
            f"{phase}/branch_{i}_total_loss": m.member_loss[i],
            f"{phase}/branch_{i}_y_loss": m.class_loss[i],
            f"{phase}/branch_{i}_c_loss": m.concept_loss[i],
            f"{phase}/branch_{i}_c_div": m.diversity[i],
            f"{phase}/branch_{i}_y_acc": m.class_acc[i],
            f"{phase}/branch_{i}_c_acc": m.concept_acc[i],
        })
    return out


def _save_checkpoint(log_dir: str, model, optimizer, scheduler, state: Dict) -> None:
    torch.save(model.state_dict(), os.path.join(log_dir, "checkpoint_model.pth"))
    torch.save(optimizer.state_dict(), os.path.join(log_dir, "checkpoint_optimizer.pt"))
    torch.save(scheduler.state_dict(), os.path.join(log_dir, "checkpoint_scheduler.pt"))
    torch.save(state, os.path.join(log_dir, "checkpoint_misc.pt"))


def _load_checkpoint(path: str, model, optimizer, scheduler, device) -> Optional[Dict]:
    model_path = os.path.join(path, "checkpoint_model.pth")
    if not os.path.isfile(model_path):
        return None
    model.load_state_dict(torch.load(model_path, map_location=device))
    optimizer.load_state_dict(torch.load(os.path.join(path, "checkpoint_optimizer.pt"), map_location=device))
    scheduler.load_state_dict(torch.load(os.path.join(path, "checkpoint_scheduler.pt")))
    return torch.load(os.path.join(path, "checkpoint_misc.pt"))


def train(args) -> Dict:
    """Train an ensemble as described by ``args`` and return a summary dict.

    ``args`` is the namespace produced by :func:`cbm_ensemble.cli.train.build_parser`.
    The summary (also written to ``summary.json``) contains the best epoch and
    the train/val/test metrics of the final epoch.
    """
    set_seed(args.seed)
    device = get_device(getattr(args, "device", None))
    os.makedirs(args.log_dir, exist_ok=True)

    # ---------------------------------------------------------------- data
    spec = get_dataset_spec(args.dataname, args.n_attributes, getattr(args, "n_classes", None))
    data_dir = resolve_data_dir(args.data_dir or spec.default_dir, getattr(args, "data_root", None))
    train_loader, val_loader, test_loader = build_dataloaders(
        spec, data_dir, args.batch_size, num_workers=args.num_workers, resolution=args.resolution,
    )
    test_loaders = split_into_folds(test_loader, args.test_folds)

    # --------------------------------------------------------------- model
    model: ConceptEnsemble = build_model_from_args(args, spec.n_classes, spec.n_attributes).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.scheduler_step, gamma=args.scheduler_gamma
    )
    loss_config = loss_config_from_args(args)

    # -------------------------------------------------------------- resume
    start_epoch, best_val_loss, best_val_acc, best_epoch = 1, float("inf"), -1.0, 0
    resumed = None
    if args.resume:
        resumed = _load_checkpoint(args.checkpoint_path or args.log_dir, model, optimizer, scheduler, device)
        if resumed is not None:
            start_epoch = resumed["epoch"] + 1
            best_val_loss = resumed.get("best_val_loss", best_val_loss)
            best_val_acc = resumed.get("best_val_acc", best_val_acc)
            best_epoch = resumed.get("best_epoch", resumed["epoch"])

    logger = Logger(os.path.join(args.log_dir, "log.txt"), mode="a" if resumed else "w")
    run_config = dict(vars(args), n_attributes=spec.n_attributes, n_classes=spec.n_classes,
                      data_dir=data_dir, package_version=__version__)
    with open(os.path.join(args.log_dir, CONFIG_FILE), "w") as handle:
        json.dump(run_config, handle, indent=2, sort_keys=True)
    logger.write(json.dumps(run_config, sort_keys=True))
    logger.write(f"Device: {device}")
    logger.write(f"Total parameters: {sum(p.numel() for p in model.parameters())}")
    logger.write(f"Trainable parameters: {sum(p.numel() for p in trainable)}")
    if args.resume:
        logger.write(f"Resumed from epoch {start_epoch - 1}." if resumed
                     else "No checkpoint found; training from scratch.")

    wandb = _init_wandb(args)
    started = time.perf_counter()
    last: Dict[str, EpochMetrics] = {}

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_metrics = run_epoch(model, train_loader, loss_config, device, optimizer)
        train_seconds = time.perf_counter() - epoch_started
        val_metrics = run_epoch(model, val_loader, loss_config, device)
        fold_metrics = [run_epoch(model, loader, loss_config, device) for loader in test_loaders]
        test_metrics = _average_folds(fold_metrics)
        scheduler.step()
        last = {"train": train_metrics, "val": val_metrics, "test": test_metrics}

        test_loss_mean, test_loss_std = _mean_std([f.loss for f in fold_metrics])
        test_acc_mean, test_acc_std = _mean_std([f.ensemble_acc for f in fold_metrics])

        # ------------------------------------------------- model selection
        if args.acc_earlystop:
            improved = val_metrics.ensemble_acc > best_val_acc
        else:
            improved = val_metrics.loss < best_val_loss
        if improved:
            best_val_loss, best_val_acc, best_epoch = val_metrics.loss, val_metrics.ensemble_acc, epoch
            torch.save(model.state_dict(), os.path.join(args.log_dir, BEST_MODEL_FILE))
            model.export_members(args.log_dir)

        # --------------------------------------------------------- logging
        lines = [
            f"\nEpoch [{epoch}/{args.epochs}]:",
            f"  [Overall]  Train Loss: {train_metrics.loss:.4f}, Train Ensemble Acc: {train_metrics.ensemble_acc:.2f}%",
            f"  [Overall]  Val   Loss: {val_metrics.loss:.4f}, Val   Ensemble Acc: {val_metrics.ensemble_acc:.2f}%",
            f"  [Overall]  Test ({args.test_folds}-fold) Loss: {test_loss_mean:.4f} ± {test_loss_std:.4f}, "
            f"Ensemble Acc: {test_acc_mean:.2f}% ± {test_acc_std:.2f}%",
            f"  [Info]     Best Val Epoch: {best_epoch}, Best Val Loss: {best_val_loss:.4f}, "
            f"Best Val Ensemble Acc: {best_val_acc:.2f}%, Model Alpha: {model.alpha.item():.4f}, "
            f"LR: {scheduler.get_last_lr()[0]:.2e}",
        ]
        for i in range(model.num_models):
            lines.append(_member_line("Train", i, train_metrics))
            lines.append(_member_line("Val", i, val_metrics))
            lines.append(_member_line("Test", i, test_metrics))
        timing = (f"  [Timing]   Epoch: {time.perf_counter() - epoch_started:.1f}s "
                  f"(train only: {train_seconds:.1f}s, {train_metrics.num_samples / max(train_seconds, 1e-9):.1f} samples/s)")
        if device.type == "cuda":
            timing += f"  [Memory] Peak GPU: {torch.cuda.max_memory_allocated() / 1024 ** 2:.0f} MB"
        lines.append(timing)
        if improved:
            lines.append(f"New best model saved at epoch {epoch}")
        logger.write("\n".join(lines))

        if wandb is not None:
            payload = {"epoch": epoch, "model_alpha": model.alpha.item(),
                       "test_mean/loss": test_loss_mean, "test_std/loss": test_loss_std,
                       "test_mean/acc": test_acc_mean, "test_std/acc": test_acc_std}
            payload.update(_wandb_metrics("train", train_metrics))
            payload.update(_wandb_metrics("val", val_metrics))
            for k, fold in enumerate(fold_metrics, start=1):
                payload.update(_wandb_metrics(f"test_fold{k}", fold))
            wandb.log(payload, step=epoch)

        # ----------------------------------------------------- checkpoints
        _save_checkpoint(args.log_dir, model, optimizer, scheduler, {
            "epoch": epoch, "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc, "best_epoch": best_epoch,
        })
        if args.save_traj and epoch % 10 == 1:
            torch.save(model.state_dict(), os.path.join(args.log_dir, f"epoch{epoch}_model.pth"))

        if epoch - best_epoch >= args.patience:
            logger.write(f"Early stopping: no validation improvement for {args.patience} epochs.")
            break

    elapsed = time.perf_counter() - started
    logger.write(f"[Total Training Time] {elapsed / 3600:.2f}h ({elapsed:.0f}s)")
    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_ensemble_acc": best_val_acc,
        "training_seconds": elapsed,
        "final_epoch": {
            phase: {"loss": m.loss, "ensemble_acc": m.ensemble_acc,
                    "member_class_acc": m.class_acc, "member_concept_acc": m.concept_acc,
                    "member_diversity": m.diversity}
            for phase, m in last.items()
        },
    }
    with open(os.path.join(args.log_dir, SUMMARY_FILE), "w") as handle:
        json.dump(summary, handle, indent=2)
    logger.close()
    if wandb is not None:
        wandb.finish()
    return summary
