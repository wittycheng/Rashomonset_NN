"""Small building blocks used by every architecture.

Attribute names (``linear``, ``fc``, ...) are part of the checkpoint format:
renaming them changes ``state_dict`` keys and breaks loading of existing
checkpoints.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Linear layer, or a two-layer perceptron when ``expand_dim > 0``.

    Used for the C -> Y classifier and for the per-concept heads of the LoRA
    ensemble. It outputs logits.
    """

    def __init__(self, input_dim: int, num_classes: int, expand_dim: int = 0):
        super().__init__()
        self.expand_dim = expand_dim
        if expand_dim:
            self.linear = nn.Linear(input_dim, expand_dim)
            self.activation = nn.ReLU()
            self.linear2 = nn.Linear(expand_dim, num_classes)
        else:
            self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        if self.expand_dim:
            x = self.linear2(self.activation(x))
        return x


class FC(nn.Module):
    """Per-concept head of a :class:`~cbm_ensemble.models.backbones.ConceptEncoder`.

    A single linear layer, or two with a ReLU in between when ``expand_dim > 0``.
    """

    def __init__(self, input_dim: int, output_dim: int, expand_dim: int = 0):
        super().__init__()
        self.expand_dim = expand_dim
        if expand_dim > 0:
            self.relu = nn.ReLU()
            self.fc_new = nn.Linear(input_dim, expand_dim)
            self.fc = nn.Linear(expand_dim, output_dim)
        else:
            self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.expand_dim > 0:
            x = self.relu(self.fc_new(x))
        return self.fc(x)
