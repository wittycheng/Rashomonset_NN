"""A tiny synthetic concept dataset for smoke tests, demos and unit tests.

Each image is a grid of cells. Concept ``k`` is "cell ``k`` is lit", and the
class label is a deterministic function of the first few concepts, so the task
is learnable through the concept bottleneck. The dataset is written in the
standard split format with image paths *relative* to the dataset directory, so
the folder can be moved or copied freely.
"""

from __future__ import annotations

import math
import os
from os.path import join
from typing import Dict, List

import numpy as np
from PIL import Image

from .base import SPLITS, write_splits


def _render(concepts: np.ndarray, image_size: int, rng: np.random.Generator) -> Image.Image:
    grid = math.ceil(math.sqrt(len(concepts)))
    cell = image_size // grid
    pixels = rng.integers(0, 60, size=(image_size, image_size, 3), dtype=np.uint8)  # dark noise
    for k, present in enumerate(concepts):
        if not present:
            continue
        row, col = divmod(k, grid)
        colour = rng.integers(170, 256, size=3, dtype=np.uint8)
        pixels[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell] = colour
    return Image.fromarray(pixels)


def class_from_concepts(concepts: np.ndarray, n_classes: int) -> int:
    """Class label encoded by the leading concepts (binary number modulo ``n_classes``)."""
    bits = max(1, math.ceil(math.log2(n_classes)))
    value = sum(int(concepts[k]) << k for k in range(min(bits, len(concepts))))
    return value % n_classes


def make_toy_dataset(out_dir: str, n_attributes: int = 6, n_classes: int = 4,
                     samples_per_split: int = 64, image_size: int = 64, seed: int = 0) -> str:
    """Write a synthetic dataset to ``out_dir`` and return that directory.

    Use it with ``--dataname custom --data_dir <out_dir> --n_attributes ...
    --n_classes ...``.
    """
    rng = np.random.default_rng(seed)
    splits: Dict[str, List[dict]] = {}
    for split in SPLITS:
        image_dir = join(out_dir, "images", split)
        os.makedirs(image_dir, exist_ok=True)
        records = []
        for index in range(samples_per_split):
            concepts = rng.integers(0, 2, size=n_attributes)
            relative = join("images", split, f"{index:05d}.png")
            _render(concepts, image_size, rng).save(join(out_dir, relative))
            records.append({
                "image_path": relative,
                "class_label": class_from_concepts(concepts, n_classes),
                "attribute_label": concepts.astype(np.float32).tolist(),
            })
        splits[split] = records
    write_splits(out_dir, splits)
    return out_dir
