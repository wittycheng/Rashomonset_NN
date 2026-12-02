"""CelebA as a concept task: 256 classes, 6 concepts.

The construction follows the Concept Embedding Models benchmark (Espinosa
Zarlenga et al., NeurIPS 2022): take the 8 most balanced face attributes; the
class label is the 8-bit number they form (2^8 = 256 classes) and only the
first 6 of them are given to the model as concepts, so the bottleneck is
deliberately incomplete.

Expected raw layout (downloaded through torchvision when missing)::

    <data_dir>/celeba/list_attr_celeba.txt
    <data_dir>/celeba/img_align_celeba/<file>.jpg
"""

from __future__ import annotations

import os
from os.path import isdir, isfile, join

from .base import split_50_25_25, splits_exist, write_splits

N_SELECTED = 8   # attributes that define the class label
N_CONCEPTS = 6   # attributes exposed as concepts


def _ensure_raw_data(data_dir: str) -> None:
    base = join(data_dir, "celeba")
    if isfile(join(base, "list_attr_celeba.txt")) and isdir(join(base, "img_align_celeba")):
        return
    from torchvision.datasets import CelebA

    os.makedirs(base, exist_ok=True)
    CelebA(root=data_dir, split="train", download=True)


def setup(data_dir: str, seed: int = 42) -> str:
    """Create ``train/val/test.pkl`` in ``data_dir``. Returns the split directory."""
    import pandas as pd

    data_dir = os.path.abspath(data_dir)
    if splits_exist(data_dir):
        return data_dir
    _ensure_raw_data(data_dir)

    base = join(data_dir, "celeba")
    image_dir = join(base, "img_align_celeba")
    attributes = pd.read_csv(join(base, "list_attr_celeba.txt"), sep=r"\s+", header=1)
    binary = (attributes + 1) // 2  # {-1, +1} -> {0, 1}
    balance = (binary.mean() - 0.5).abs()
    selected = balance.nsmallest(N_SELECTED).index.tolist()
    print(f"[CelebA] selected attributes: {selected}")

    samples = []
    for filename, row in binary[selected].iterrows():
        bits = [int(v) for v in row.values.tolist()]
        samples.append({
            "image_path": join(image_dir, filename),
            "class_label": int("".join(map(str, bits)), 2),
            "attribute_label": bits[:N_CONCEPTS],
        })

    splits = split_50_25_25(samples, seed=seed, fallback_unstratified=True)
    write_splits(data_dir, splits)
    print(f"[CelebA] wrote splits to {data_dir}: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    return data_dir
