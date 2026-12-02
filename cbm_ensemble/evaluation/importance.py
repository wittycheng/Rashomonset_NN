"""Which concepts does each member rely on? (SHAP concept importance)

For every member, Kernel SHAP (Lundberg & Lee, NeurIPS 2017) explains the
member's C -> Y classifier on the concept activations it produces for a sample
of images. The mean absolute SHAP value of a concept, over samples and classes,
is that concept's importance for the member. Comparing the importance vectors
of two members tells whether they base their decisions on the same concepts:
the central question for a diverse concept-bottleneck ensemble.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..models.base import ConceptEnsemble
from ..utils import mean_std_offdiagonal


def collect_images(loader: DataLoader, sample_size: int) -> torch.Tensor:
    """The first ``sample_size`` images of a loader, as one CPU tensor."""
    images, count = [], 0
    for batch in loader:
        images.append(batch["img"])
        count += batch["img"].size(0)
        if count >= sample_size:
            break
    if not images:
        raise ValueError("The data loader is empty; cannot build a SHAP background set.")
    return torch.cat(images, dim=0)[:sample_size]


def member_concept_importance(model: ConceptEnsemble, index: int, images: torch.Tensor,
                              device: torch.device, nsamples: int = 250,
                              batch_size: int = 64) -> np.ndarray:
    """Importance vector ``[n_attributes]`` of member ``index``.

    The member's concept logits for ``images`` serve both as the SHAP
    background distribution and as the points to explain. ``nsamples`` is the
    number of coalitions Kernel SHAP evaluates per explained point.
    """
    import shap

    model.eval()
    with torch.no_grad():
        concepts = torch.cat([
            model.member_concepts(images[start:start + batch_size].to(device), index).cpu()
            for start in range(0, len(images), batch_size)
        ]).numpy()

    def classify(concept_array: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.from_numpy(concept_array).float().to(device)
            return model.member_classify(tensor, index).cpu().numpy()

    explainer = shap.KernelExplainer(classify, concepts)
    values = explainer.shap_values(concepts, nsamples=nsamples, silent=True)

    # shap returns either a list with one [samples, features] array per class
    # or a single [samples, features, classes] array, depending on its version.
    if isinstance(values, list):
        return np.mean(np.abs(np.array(values)), axis=(0, 1))
    values = np.abs(values)
    return values.mean(axis=(0, 2)) if values.ndim == 3 else values.mean(axis=0)


def cosine_matrix(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Pairwise cosine similarity between importance vectors."""
    stacked = np.stack(vectors)
    norms = np.linalg.norm(stacked, axis=1)
    return (stacked @ stacked.T) / (norms[:, None] * norms[None, :] + 1e-8)


def top_k_union(vectors: Sequence[np.ndarray], k: int = 10) -> List[int]:
    """Sorted indices of concepts that are among the ``k`` most important for any member."""
    union = set()
    for vector in vectors:
        union.update(np.argsort(-vector)[:k].tolist())
    return sorted(union)


def _write_matrix(path: str, header: str, keys: List[str], matrix: np.ndarray, footer: str) -> None:
    with open(path, "w") as handle:
        handle.write(header + "\n")
        handle.write("      " + " ".join(f"{key:^12}" for key in keys) + "\n")
        for i, key in enumerate(keys):
            handle.write(f"{key:<6}: " + " ".join(f"{v:<12.4f}" for v in matrix[i]) + "\n")
        handle.write("\n" + footer + "\n")


def evaluate_concept_importance(model: ConceptEnsemble, loader: DataLoader, device: torch.device,
                                output_dir: str, sample_size: int = 250, nsamples: int = 250,
                                top_k: int = 10, seed: int = 0,
                                concept_names: Optional[Sequence[str]] = None) -> Dict:
    """Compute per-member concept importance and how much the members agree on it.

    Files written to ``output_dir``:

    * ``concept_importance.csv`` - importance of every concept (rows) for every
      member (columns)
    * ``top_features_children.txt`` - the ``top_k`` concepts of each member
    * ``VI_cosine_similarity_children.txt`` - cosine similarity between members'
      full importance vectors
    * ``VI_cosine_similarity_children_union_top10.txt`` - the same, restricted to
      the union of all members' ``top_k`` concepts

    ``concept_names`` optionally labels the concepts in the reports. Returns a
    dict with the importance matrix, both similarity summaries and the union.
    Runtime grows with ``num_models * sample_size * nsamples``.
    """
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(seed)  # Kernel SHAP samples coalitions with NumPy's global RNG
    images = collect_images(loader, sample_size)

    keys = [f"child_model_{i}" for i in range(model.num_models)]
    vectors = []
    for i in range(model.num_models):
        print(f"Computing SHAP concept importance for member {i} ...", flush=True)
        vectors.append(member_concept_importance(model, i, images, device, nsamples))
    n_concepts = len(vectors[0])
    labels = list(concept_names) if concept_names is not None else [str(k) for k in range(n_concepts)]

    table = pd.DataFrame(np.stack(vectors, axis=1), columns=keys)
    table.insert(0, "concept", labels)
    table.to_csv(os.path.join(output_dir, "concept_importance.csv"), index=False)

    full = cosine_matrix(vectors)
    full_mean, full_std = mean_std_offdiagonal(full)
    _write_matrix(
        os.path.join(output_dir, "VI_cosine_similarity_children.txt"),
        "Cosine Similarity Matrix between child models (C->Y part):", keys, full,
        f"Mean Cosine Similarity between child models (C->Y part): {full_mean:.4f} ± {full_std:.4f}",
    )

    union = top_k_union(vectors, top_k)
    restricted = cosine_matrix([v[union] for v in vectors])
    union_mean, union_std = mean_std_offdiagonal(restricted)
    _write_matrix(
        os.path.join(output_dir, "VI_cosine_similarity_children_union_top10.txt"),
        f"A total of {len(union)} unique important concepts are used for comparison.\n"
        f"Union of important concept indices: {union}\n"
        f"Cosine Similarity Matrix between child models (C->Y part), based on union of top-{top_k} indices:",
        keys, restricted,
        f"Mean Cosine Similarity between child models (C->Y part), based on union of "
        f"top-{top_k} indices: {union_mean:.4f} ± {union_std:.4f}",
    )

    with open(os.path.join(output_dir, "top_features_children.txt"), "w") as handle:
        handle.write(f"Top {top_k} features for each child model (C->Y part):\n")
        for key, vector in zip(keys, vectors):
            handle.write(f"\n{key}:\n")
            for index in np.argsort(-vector)[:top_k]:
                name = f" ({labels[index]})" if concept_names is not None else ""
                handle.write(f"  Feature id {index:<4}{name} importance: {vector[index]:.6f}\n")

    return {
        "importance": np.stack(vectors),
        "cosine": {"mean": full_mean, "std": full_std},
        "cosine_union_top_k": {"mean": union_mean, "std": union_std},
        "union": union,
    }
