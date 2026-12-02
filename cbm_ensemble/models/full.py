"""Ensembles of complete networks, and the shared-encoder variant.

* :class:`FullEnsemble` - every member is an independent X -> C -> Y network
  (experiments ``X2C`` and ``random``).
* :class:`SharedEncoderEnsemble` - one X -> C network, one C -> Y head per
  member (experiment ``C2Y``).
"""

from __future__ import annotations

from typing import Iterator, List, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ..config import DEFAULT_BACKBONE
from .backbones import ConceptEncoder
from .base import ConceptEnsemble
from .layers import MLP


class CBMBranch(nn.Module):
    """A single concept bottleneck model: X -> C -> Y."""

    def __init__(self, num_classes: int, n_attributes: int, backbone_name: str = DEFAULT_BACKBONE,
                 expand_dim: int = 0, freeze_backbone: bool = False):
        super().__init__()
        self.model_x_to_c = ConceptEncoder(backbone_name, n_attributes, expand_dim, freeze_backbone)
        self.model_c_to_y = MLP(n_attributes, num_classes, expand_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        concepts = self.model_x_to_c(x)
        return self.model_c_to_y(concepts), concepts


class FullEnsemble(ConceptEnsemble):
    """``num_models`` independent :class:`CBMBranch` networks."""

    def __init__(self, num_models: int, num_classes: int, n_attributes: int,
                 backbone_name: str = DEFAULT_BACKBONE, expand_dim: int = 0,
                 freeze_backbone: bool = False, gradient_checkpointing: bool = False):
        super().__init__(num_models)
        self.gradient_checkpointing = gradient_checkpointing
        self.branches = nn.ModuleList(
            CBMBranch(num_classes, n_attributes, backbone_name, expand_dim, freeze_backbone)
            for _ in range(num_models)
        )
        self._register_alpha()

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        class_logits, concept_logits = [], []
        for branch in self.branches:
            if self.gradient_checkpointing and torch.is_grad_enabled():
                y, c = checkpoint(branch, x, use_reentrant=False)
            else:
                y, c = branch(x)
            class_logits.append(y)
            concept_logits.append(c)
        return class_logits, concept_logits

    def member_concepts(self, x: torch.Tensor, index: int) -> torch.Tensor:
        return self.branches[index].model_x_to_c(x)

    def member_classifier(self, index: int) -> nn.Module:
        return self.branches[index].model_c_to_y

    def alpha_grad_parameters(self) -> Iterator[nn.Parameter]:
        for branch in self.branches:
            yield from branch.model_x_to_c.all_fc.parameters()


class _ClassifierBranch(nn.Module):
    """Wrapper that fixes the checkpoint key ``branches_c_to_y.<i>.model_c_to_y``."""

    def __init__(self, n_attributes: int, num_classes: int, expand_dim: int):
        super().__init__()
        self.model_c_to_y = MLP(n_attributes, num_classes, expand_dim)

    def forward(self, concepts: torch.Tensor) -> torch.Tensor:
        return self.model_c_to_y(concepts)


class SharedEncoderEnsemble(ConceptEnsemble):
    """One shared X -> C encoder with ``num_models`` separate C -> Y heads.

    All members see the same concept predictions, so diversity is measured on
    the class predictions instead.
    """

    shares_concepts = True
    diversity_space = "labels"

    def __init__(self, num_models: int, num_classes: int, n_attributes: int,
                 backbone_name: str = DEFAULT_BACKBONE, expand_dim: int = 0,
                 freeze_backbone: bool = False):
        super().__init__(num_models)
        self.model_x_to_c = ConceptEncoder(backbone_name, n_attributes, expand_dim, freeze_backbone)
        self.branches_c_to_y = nn.ModuleList(
            _ClassifierBranch(n_attributes, num_classes, expand_dim) for _ in range(num_models)
        )
        self._register_alpha()

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        concepts = self.model_x_to_c(x)
        class_logits = [branch(concepts) for branch in self.branches_c_to_y]
        return class_logits, [concepts] * self.num_models

    def member_concepts(self, x: torch.Tensor, index: int) -> torch.Tensor:
        return self.model_x_to_c(x)

    def member_classifier(self, index: int) -> nn.Module:
        return self.branches_c_to_y[index].model_c_to_y

    def alpha_grad_parameters(self) -> Iterator[nn.Parameter]:
        for branch in self.branches_c_to_y:
            yield from branch.model_c_to_y.parameters()
