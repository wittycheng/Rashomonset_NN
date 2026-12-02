"""How similar are the members of an ensemble to each other?

Four pairwise measures are computed on a data split:

* cosine similarity of class logits,
* normalised Hamming distance of predicted classes (disagreement rate),
* cosine similarity of concept logits,
* centred kernel alignment (CKA; Kornblith et al., ICML 2019) of concept
  logits, with a linear and an RBF kernel.

Lower similarity / higher disagreement means a more diverse ensemble. The
concept-level measures are skipped for architectures whose members share one
concept encoder.
"""

from __future__ import annotations

import itertools
import json
import os
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..models.base import ConceptEnsemble
from ..utils import Logger, mean_std_offdiagonal


def gram_linear(x: torch.Tensor) -> torch.Tensor:
    """Gram matrix of the rows of ``x`` under a linear kernel."""
    return x @ x.T


def gram_rbf(x: torch.Tensor, threshold: float = 1.0) -> torch.Tensor:
    """Gram matrix under an RBF kernel whose bandwidth is ``threshold`` times the median distance."""
    dot = x @ x.T
    squared_norms = torch.diag(dot)
    squared_distance = -2 * dot + squared_norms[:, None] + squared_norms[None, :]
    median = torch.median(squared_distance)
    return torch.exp(-squared_distance / (2 * threshold ** 2 * median + 1e-9))


def center_gram(gram: torch.Tensor) -> torch.Tensor:
    """Centre a Gram matrix (equivalent to centring the features)."""
    if not torch.all(torch.isfinite(gram)):
        raise ValueError("Gram matrix contains non-finite values.")
    means = gram.mean(dim=0)
    return gram - means[:, None] - means[None, :] + means.mean()


def cka(x1: torch.Tensor, x2: torch.Tensor,
        kernel: Callable[[torch.Tensor], torch.Tensor] = gram_rbf) -> float:
    """Centred kernel alignment between two representations of the same samples.

    ``x1`` and ``x2`` are ``[n_samples, dim]``. The result is in ``[0, 1]``;
    1 means identical up to rotation and isotropic scaling.
    """
    gram1 = center_gram(kernel(x1.cpu().float()))
    gram2 = center_gram(kernel(x2.cpu().float()))
    hsic = torch.dot(gram1.flatten(), gram2.flatten())
    value = hsic / (torch.norm(gram1, p="fro") * torch.norm(gram2, p="fro") + 1e-9)
    return min(float(value), 1.0)


@torch.no_grad()
def collect_predictions(model: ConceptEnsemble, loader: DataLoader,
                        device: torch.device) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Class and concept logits of every member over a whole loader (on CPU)."""
    model.eval()
    class_logits = [[] for _ in range(model.num_models)]
    concept_logits = [[] for _ in range(model.num_models)]
    for batch in loader:
        y, c = model(batch["img"].to(device))
        for i in range(model.num_models):
            class_logits[i].append(y[i].cpu())
            concept_logits[i].append(c[i].cpu())
    return [torch.cat(v) for v in class_logits], [torch.cat(v) for v in concept_logits]


def _pairwise(n: int, fn: Callable[[int, int], float], diagonal: float) -> np.ndarray:
    matrix = np.full((n, n), diagonal, dtype=float)
    for i, j in itertools.combinations(range(n), 2):
        matrix[i, j] = matrix[j, i] = fn(i, j)
    return matrix


def prediction_similarity(class_logits: List[torch.Tensor], concept_logits: List[torch.Tensor],
                          include_concepts: bool = True) -> Dict[str, np.ndarray]:
    """Member-by-member similarity matrices from collected predictions.

    Keys: ``class_cosine``, ``class_hamming`` and, if ``include_concepts``,
    ``concept_cosine``, ``concept_cka_linear``, ``concept_cka_rbf``.
    """
    n = len(class_logits)
    labels = [y.argmax(dim=1) for y in class_logits]
    result = {
        "class_cosine": _pairwise(
            n, lambda i, j: F.cosine_similarity(class_logits[i], class_logits[j]).mean().item(), 1.0),
        "class_hamming": _pairwise(
            n, lambda i, j: (labels[i] != labels[j]).float().mean().item(), 0.0),
    }
    if include_concepts:
        result["concept_cosine"] = _pairwise(
            n, lambda i, j: F.cosine_similarity(concept_logits[i], concept_logits[j]).mean().item(), 1.0)
        result["concept_cka_linear"] = _pairwise(
            n, lambda i, j: cka(concept_logits[i], concept_logits[j], gram_linear), 1.0)
        result["concept_cka_rbf"] = _pairwise(
            n, lambda i, j: cka(concept_logits[i], concept_logits[j], gram_rbf), 1.0)
    return result


_TITLES = {
    "class_cosine": "Average Cosine Similarity of Class Predictions (Y)",
    "class_hamming": "Normalized Hamming Distance of Class Predictions (Y) [Disagreement Rate]",
    "concept_cosine": "Average Cosine Similarity of Concept Predictions (C)",
    "concept_cka_linear": "Centered Kernel Alignment (CKA) with Linear Kernel [Concept Representations]",
    "concept_cka_rbf": "Centered Kernel Alignment (CKA) with RBF Kernel [Concept Representations]",
}


def evaluate_similarity(model: ConceptEnsemble, loader: DataLoader, device: torch.device,
                        output_dir: str) -> Dict[str, Dict[str, float]]:
    """Compute all similarity measures on ``loader`` and write the reports.

    Files written to ``output_dir``:

    * ``similarity_analysis_results.txt`` - every matrix with its mean ± std
      over distinct member pairs
    * ``similarity_summary.json`` - the mean and std of each measure

    Returns the summary as a dict ``{measure: {"mean": ..., "std": ...}}``.
    """
    os.makedirs(output_dir, exist_ok=True)
    logger = Logger(os.path.join(output_dir, "similarity_analysis_results.txt"))
    class_logits, concept_logits = collect_predictions(model, loader, device)
    matrices = prediction_similarity(class_logits, concept_logits,
                                     include_concepts=not model.shares_concepts)

    names = [f"Model {i}" for i in range(model.num_models)]
    summary = {}
    logger.write(f"Similarity analysis over {len(class_logits[0])} samples, {model.num_models} members")
    for key, matrix in matrices.items():
        mean, std = mean_std_offdiagonal(matrix)
        summary[key] = {"mean": mean, "std": std}
        logger.write(f"\n{_TITLES[key]}:")
        logger.write(pd.DataFrame(matrix, index=names, columns=names).to_string(float_format="%.4f"))
        logger.write(f"Mean across member pairs: {mean:.4f} ± {std:.4f}")
    if model.shares_concepts:
        logger.write("\nConcept-level measures skipped: all members share one concept encoder.")
    logger.close()

    with open(os.path.join(output_dir, "similarity_summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    return summary
