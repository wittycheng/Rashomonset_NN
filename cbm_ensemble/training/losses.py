"""Loss terms of the ensemble objectives.

Notation: member ``i`` of ``N`` produces class logits ``y_i`` and concept
logits ``c_i``.

* ``L_y(i)`` - cross-entropy of ``y_i`` against the class label.
* ``L_c(i)`` - binary cross-entropy of ``c_i`` against the concept labels,
  averaged over concepts.
* ``D(i)``   - diversity of member ``i``: one minus its mean cosine similarity
  to the other members' predictions (which are treated as constants).

Objectives (``lambda`` = ``--lambda_c_acc``, ``alpha`` = adaptive weight):

``diverse``, diversity on concepts (``Lora``, ``X2C``)::

    max_i L_y(i) + lambda * ( max_i L_c(i) - alpha * mean_i D(i) )

``diverse``, diversity on class predictions (``C2Y``)::

    max_i L_y(i) + lambda * max_i L_c(i) - alpha * mean_i D(i)

``independent`` (``Lora_random``, ``random``)::

    sum_i ( L_y(i) + lambda * L_c(i) )

Optional regularisers, each averaged over members, can be added to any of them:
an L1 penalty on concept probabilities and an L1 penalty on the C -> Y weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

from ..models.base import ConceptEnsemble

OBJECTIVES = ("diverse", "independent")


@dataclass
class LossConfig:
    """Hyper-parameters of the training objective.

    Attributes
    ----------
    objective:
        ``"diverse"`` or ``"independent"``.
    lambda_c:
        Weight of the concept loss relative to the classification loss.
    alpha_min, alpha_max:
        Range of the adaptive diversity weight ``alpha``.
    lambda_concept_l1:
        Weight of the L1 penalty on predicted concept probabilities (sparse
        concept activations). ``0`` disables it.
    lambda_weight_l1:
        Weight of the L1 penalty on each member's C -> Y weights (sparse
        classifiers). ``0`` disables it.
    """

    objective: str = "diverse"
    lambda_c: float = 1.0
    alpha_min: float = 0.5
    alpha_max: float = 1.0
    lambda_concept_l1: float = 0.0
    lambda_weight_l1: float = 0.0

    def __post_init__(self) -> None:
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got '{self.objective}'")
        if self.alpha_max < self.alpha_min:
            raise ValueError(
                f"alpha_max ({self.alpha_max}) must be >= alpha_min ({self.alpha_min})"
            )


@dataclass
class LossOutput:
    """Result of :func:`compute_losses` for one batch.

    ``total`` is the scalar to back-propagate. The lists hold one detached
    value per member and are only used for logging.
    """

    total: torch.Tensor
    member_total: List[float]
    class_loss: List[float]
    concept_loss: List[float]
    diversity: List[float]
    extras: Dict[str, List[float]] = field(default_factory=dict)


def q_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mean over the batch of the cosine similarity between rows of ``a`` and ``b``."""
    a = F.normalize(a, p=2, dim=1, eps=eps)
    b = F.normalize(b, p=2, dim=1, eps=eps)
    return (a * b).sum(dim=1).mean()


def diversity_losses(predictions: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    """Diversity ``D(i)`` of every member.

    ``D(i) = 1 - mean_{j != i} cos(p_i, stop_gradient(p_j))``. It is 0 when all
    members agree and grows as member ``i`` moves away from the others.
    A single-member ensemble has diversity 0.
    """
    n = len(predictions)
    if n < 2:
        return [predictions[0].new_zeros(()) for _ in predictions]
    losses = []
    for i in range(n):
        similarity = sum(
            q_cosine(predictions[i], predictions[j].detach()) for j in range(n) if j != i
        )
        losses.append(1.0 - similarity / (n - 1))
    return losses


def alpha_from_avg_grad(avg_grad: torch.Tensor, alpha_min: float, alpha_max: float) -> torch.Tensor:
    """Map a non-negative mean gradient magnitude to ``[alpha_min, alpha_max)``.

    ``sigmoid(g)`` lies in ``[0.5, 1)`` for ``g >= 0``; it is rescaled to
    ``[0, 1)`` so that a vanishing gradient gives exactly ``alpha_min``.
    Larger gradients on the concept heads therefore mean a stronger push
    towards diversity.
    """
    scaled = ((torch.sigmoid(avg_grad) - 0.5) * 2.0).clamp(0.0, 1.0)
    return alpha_min + (alpha_max - alpha_min) * scaled


@torch.no_grad()
def update_alpha(model: ConceptEnsemble, alpha_min: float, alpha_max: float) -> None:
    """Set ``model.alpha`` from the current gradients (call after ``backward``).

    The statistic is the mean, over the parameter tensors returned by
    ``model.alpha_grad_parameters()``, of each tensor's mean absolute gradient.
    """
    grad_sum, count = 0.0, 0
    for parameter in model.alpha_grad_parameters():
        if parameter.grad is not None:
            grad_sum = grad_sum + parameter.grad.abs().mean()
            count += 1
    if count > 0:
        model.alpha.data.copy_(alpha_from_avg_grad(grad_sum / count, alpha_min, alpha_max))


def compute_losses(model: ConceptEnsemble, class_logits: Sequence[torch.Tensor],
                   concept_logits: Sequence[torch.Tensor], class_labels: torch.Tensor,
                   concept_labels: torch.Tensor, config: LossConfig) -> LossOutput:
    """Evaluate the training objective for one batch (see the module docstring)."""
    n = len(class_logits)
    lam = config.lambda_c
    diverse = config.objective == "diverse"

    class_loss = [F.cross_entropy(y, class_labels) for y in class_logits]
    concept_loss = [F.binary_cross_entropy_with_logits(c, concept_labels) for c in concept_logits]

    predictions = concept_logits if model.diversity_space == "concepts" else class_logits
    # For the independent objective diversity is only reported, never optimised.
    with torch.set_grad_enabled(diverse and torch.is_grad_enabled()):
        diversity = diversity_losses(predictions)

    extras: Dict[str, List[float]] = {}
    regulariser = class_loss[0].new_zeros(())
    member_regulariser = [0.0] * n
    if config.lambda_concept_l1 > 0:
        terms = [torch.sigmoid(c).mean() for c in concept_logits]
        regulariser = regulariser + config.lambda_concept_l1 * torch.stack(terms).mean()
        extras["concept_l1"] = [t.item() for t in terms]
        member_regulariser = [r + config.lambda_concept_l1 * t.item() for r, t in zip(member_regulariser, terms)]
    if config.lambda_weight_l1 > 0:
        terms = [
            sum(p.abs().sum() for name, p in model.member_classifier(i).named_parameters() if "weight" in name)
            for i in range(n)
        ]
        regulariser = regulariser + config.lambda_weight_l1 * torch.stack(terms).mean()
        extras["weight_l1"] = [t.item() for t in terms]
        member_regulariser = [r + config.lambda_weight_l1 * t.item() for r, t in zip(member_regulariser, terms)]

    if diverse:
        alpha = model.alpha
        worst_class = torch.stack(class_loss).max()
        worst_concept = torch.stack(concept_loss).max()
        mean_diversity = torch.stack(diversity).mean()
        if model.diversity_space == "concepts":
            total = worst_class + lam * (worst_concept - alpha * mean_diversity)
            member_total = [
                (ly + lam * (lc - alpha * d)).item()
                for ly, lc, d in zip(class_loss, concept_loss, diversity)
            ]
        else:
            total = worst_class + lam * worst_concept - alpha * mean_diversity
            member_total = [
                (ly + lam * lc - alpha * d).item()
                for ly, lc, d in zip(class_loss, concept_loss, diversity)
            ]
    else:
        total = torch.stack(class_loss).sum() + lam * torch.stack(concept_loss).sum()
        member_total = [(ly + lam * lc).item() for ly, lc in zip(class_loss, concept_loss)]

    return LossOutput(
        total=total + regulariser,
        member_total=[m + r for m, r in zip(member_total, member_regulariser)],
        class_loss=[v.item() for v in class_loss],
        concept_loss=[v.item() for v in concept_loss],
        diversity=[v.item() for v in diversity],
        extras=extras,
    )
