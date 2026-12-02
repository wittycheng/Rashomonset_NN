"""The interface every ensemble architecture implements.

Training and evaluation code is written against :class:`ConceptEnsemble` only,
so a new architecture works everywhere once it implements this interface.
"""

from __future__ import annotations

from typing import Iterator, List, Tuple

import torch
import torch.nn as nn


class ConceptEnsemble(nn.Module):
    """An ensemble of ``num_models`` concept bottleneck models.

    Subclasses must implement :meth:`forward`, :meth:`member_concepts`,
    :meth:`member_classifier` and :meth:`alpha_grad_parameters`, and call
    :meth:`_register_alpha` at the end of ``__init__``.

    Class attributes
    ----------------
    shares_concepts:
        ``True`` when all members read the same concept predictions (one shared
        X -> C encoder). Concept-level diversity is then meaningless.
    diversity_space:
        ``"concepts"`` or ``"labels"``: the predictions on which member
        disagreement is rewarded by the diversity objective.
    """

    shares_concepts: bool = False
    diversity_space: str = "concepts"

    def __init__(self, num_models: int):
        super().__init__()
        if num_models < 1:
            raise ValueError("num_models must be at least 1")
        self.num_models = num_models

    def _register_alpha(self) -> None:
        # Weight of the diversity term. It is overwritten after every training
        # step from gradient magnitudes (see training.losses.update_alpha).
        # Registered last so that parameter order matches existing checkpoints.
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Run all members on an image batch.

        Returns ``(class_logits, concept_logits)``: two lists with one entry
        per member, of shapes ``[B, num_classes]`` and ``[B, n_attributes]``.
        """
        raise NotImplementedError

    def member_concepts(self, x: torch.Tensor, index: int) -> torch.Tensor:
        """Concept logits ``[B, n_attributes]`` of member ``index`` for images ``x``."""
        raise NotImplementedError

    def member_classifier(self, index: int) -> nn.Module:
        """The C -> Y module of member ``index`` (maps concept logits to class logits)."""
        raise NotImplementedError

    def member_classify(self, concepts: torch.Tensor, index: int) -> torch.Tensor:
        """Class logits of member ``index`` for the given concept logits."""
        return self.member_classifier(index)(concepts)

    def alpha_grad_parameters(self) -> Iterator[nn.Parameter]:
        """Parameters whose gradient magnitude drives the adaptive ``alpha``."""
        raise NotImplementedError

    def export_members(self, out_dir: str) -> None:
        """Write each member as a standalone artefact, if the architecture supports it."""
