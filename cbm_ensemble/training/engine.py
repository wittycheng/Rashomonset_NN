"""One pass over a data loader: the loop shared by training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from ..models.base import ConceptEnsemble
from ..utils import AverageMeter, accuracy, binary_accuracy
from .losses import LossConfig, compute_losses, update_alpha


@dataclass
class EpochMetrics:
    """Sample-weighted averages over one pass of a loader.

    Scalars describe the ensemble; every list has one entry per member.
    Accuracies are percentages.
    """

    loss: float
    ensemble_acc: float
    member_loss: List[float]
    class_loss: List[float]
    concept_loss: List[float]
    diversity: List[float]
    class_acc: List[float]
    concept_acc: List[float]
    extras: Dict[str, List[float]] = field(default_factory=dict)
    num_samples: int = 0


def run_epoch(model: ConceptEnsemble, loader: DataLoader, config: LossConfig,
              device: torch.device, optimizer: Optional[torch.optim.Optimizer] = None) -> EpochMetrics:
    """Run ``model`` over ``loader`` once.

    With an ``optimizer`` the model is trained: for each batch the objective is
    back-propagated, ``alpha`` is refreshed (diverse objective only) and the
    optimizer steps. Without one the model is evaluated with gradients disabled.

    The ensemble prediction is the average of the members' class logits.
    """
    is_training = optimizer is not None
    n = model.num_models
    model.train(is_training)

    total_loss, ensemble_acc = AverageMeter(), AverageMeter()
    keys = ("member_loss", "class_loss", "concept_loss", "diversity", "class_acc", "concept_acc")
    meters = {key: [AverageMeter() for _ in range(n)] for key in keys}
    extra_meters: Dict[str, List[AverageMeter]] = {}

    with torch.set_grad_enabled(is_training):
        for batch in loader:
            images = batch["img"].to(device, non_blocking=True)
            class_labels = batch["class_label"].to(device, non_blocking=True)
            concept_labels = batch["attribute_label"].float().to(device, non_blocking=True)
            batch_size = images.size(0)

            if is_training:
                optimizer.zero_grad(set_to_none=True)

            class_logits, concept_logits = model(images)
            losses = compute_losses(model, class_logits, concept_logits, class_labels, concept_labels, config)

            if is_training:
                losses.total.backward()
                if config.objective == "diverse":
                    update_alpha(model, config.alpha_min, config.alpha_max)
                optimizer.step()

            total_loss.update(losses.total.item(), batch_size)
            for i in range(n):
                meters["member_loss"][i].update(losses.member_total[i], batch_size)
                meters["class_loss"][i].update(losses.class_loss[i], batch_size)
                meters["concept_loss"][i].update(losses.concept_loss[i], batch_size)
                meters["diversity"][i].update(losses.diversity[i], batch_size)
                meters["class_acc"][i].update(accuracy(class_logits[i], class_labels), batch_size)
                meters["concept_acc"][i].update(
                    binary_accuracy(torch.sigmoid(concept_logits[i]), concept_labels), batch_size
                )
            for name, values in losses.extras.items():
                bucket = extra_meters.setdefault(name, [AverageMeter() for _ in range(n)])
                for i, value in enumerate(values):
                    bucket[i].update(value, batch_size)

            mean_logits = torch.stack([y.detach() for y in class_logits], dim=0).mean(dim=0)
            ensemble_acc.update(accuracy(mean_logits, class_labels), batch_size)

    return EpochMetrics(
        loss=total_loss.avg,
        ensemble_acc=ensemble_acc.avg,
        extras={name: [m.avg for m in bucket] for name, bucket in extra_meters.items()},
        num_samples=total_loss.count,
        **{key: [m.avg for m in meters[key]] for key in keys},
    )
