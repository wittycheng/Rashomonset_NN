"""Small utilities shared by training and evaluation."""

from __future__ import annotations

import os
import random
import sys
from typing import Optional, Sequence

import numpy as np
import torch


class Logger:
    """Write messages to standard output and, optionally, to a file.

    Every call to :meth:`write` emits one line. The file is flushed after each
    line so that a log can be followed with ``tail -f`` while a job runs.
    """

    def __init__(self, path: Optional[str] = None, mode: str = "w"):
        self.file = None
        if path is not None:
            directory = os.path.dirname(path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            self.file = open(path, mode)

    def write(self, message: str = "") -> None:
        print(message, file=sys.stdout, flush=True)
        if self.file is not None:
            self.file.write(message + "\n")
            self.file.flush()

    def close(self) -> None:
        if self.file is not None and not self.file.closed:
            self.file.close()

    def __enter__(self) -> "Logger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class AverageMeter:
    """Running average of a scalar, weighted by the number of samples."""

    def __init__(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


def accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
    """Top-1 classification accuracy in percent."""
    predictions = logits.argmax(dim=1)
    return (predictions == target.to(logits.device)).float().mean().item() * 100.0


def binary_accuracy(probabilities: torch.Tensor, target: torch.Tensor) -> float:
    """Accuracy in percent over all binary concept predictions (threshold 0.5)."""
    predictions = (probabilities >= 0.5).long()
    target = target.to(probabilities.device).long()
    return (predictions == target).float().mean().item() * 100.0


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all GPUs)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: Optional[str] = None) -> torch.device:
    """Return the requested device, defaulting to CUDA when it is available."""
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def mean_std_offdiagonal(matrix: np.ndarray) -> Sequence[float]:
    """Mean and standard deviation of the strictly upper-triangular entries.

    Used to summarise a symmetric member-by-member matrix by its distinct
    pairs. Returns ``(nan, nan)`` for a single-member ensemble.
    """
    values = matrix[np.triu_indices(matrix.shape[0], k=1)]
    if values.size == 0:
        return float("nan"), float("nan")
    return float(values.mean()), float(values.std())
