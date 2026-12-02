"""Derm7pt (seven-point checklist dermatology): 2 classes, 7 concepts.

The task is nevus (0) versus melanoma (1); cases with any other diagnosis are
dropped. The seven concepts are the checklist criteria, binarised as
absent (0) / present in any form (1). The official train/valid/test index
files are used for the split.

Expected raw layout (the official ``release_v0`` archive)::

    <data_dir>/meta/meta.csv
    <data_dir>/meta/{train,valid,test}_indexes.csv
    <data_dir>/images/...

``data_dir`` may also be the parent folder of ``release_v0``.
"""

from __future__ import annotations

import os
from os.path import exists, isdir, join
from typing import Dict

import numpy as np

from .base import splits_exist, write_splits

CONCEPT_COLUMNS = [
    "pigment_network",
    "streaks",
    "pigmentation",
    "regression_structures",
    "dots_and_globules",
    "blue_whitish_veil",
    "vascular_structures",
]


def find_root(data_dir: str) -> str:
    """Return the folder that contains ``meta/meta.csv`` and ``images/``."""
    for candidate in (data_dir, join(data_dir, "release_v0")):
        if exists(join(candidate, "meta", "meta.csv")) and isdir(join(candidate, "images")):
            return candidate
    raise FileNotFoundError(
        f"Cannot find Derm7pt under {data_dir}: expected meta/meta.csv and images/ "
        f"in it or in its release_v0 sub-folder."
    )


def _case_insensitive_index(image_dir: str) -> Dict[str, str]:
    index: Dict[str, str] = {}
    for directory, _, filenames in os.walk(image_dir):
        for filename in filenames:
            full = join(directory, filename)
            index[os.path.relpath(full, image_dir).lower()] = full
    return index


def _concept_to_binary(value) -> float:
    import pandas as pd

    if pd.isna(value):
        return 0.0
    return 0.0 if str(value).strip().lower() == "absent" else 1.0


def setup(data_dir: str, image_column: str = "derm", force: bool = False) -> str:
    """Create ``train/val/test.pkl`` next to the raw data.

    ``image_column`` selects dermoscopic (``"derm"``) or clinical (``"clinic"``)
    photographs. Returns the directory that holds the split files, which is the
    Derm7pt root found by :func:`find_root`.
    """
    import pandas as pd

    if image_column not in ("derm", "clinic"):
        raise ValueError("image_column must be 'derm' or 'clinic'")
    root = find_root(os.path.abspath(data_dir))
    if splits_exist(root) and not force:
        return root

    meta = pd.read_csv(join(root, "meta", "meta.csv"))
    image_dir = join(root, "images")
    file_index = _case_insensitive_index(image_dir)

    concepts = np.array(
        [[_concept_to_binary(v) for v in meta[column]] for column in CONCEPT_COLUMNS],
        dtype=np.float32,
    ).T  # [n_cases, 7]
    diagnosis = meta["diagnosis"].fillna("").astype(str).str.strip().str.lower()
    is_melanoma = diagnosis.str.contains("melanoma").to_numpy()
    is_nevus = diagnosis.str.contains("nevus").to_numpy()

    def resolve(relative: str) -> str:
        path = join(image_dir, relative)
        if exists(path):
            return path
        if relative.lower() in file_index:
            return file_index[relative.lower()]
        raise FileNotFoundError(f"Image not found: {path}")

    def build(split: str):
        indexes = pd.read_csv(join(root, "meta", f"{split}_indexes.csv"))["indexes"].to_numpy().astype(int)
        records = []
        for i in indexes:
            i = int(i)
            if not (is_melanoma[i] or is_nevus[i]):
                continue
            records.append({
                "image_path": resolve(str(meta.loc[i, image_column])),
                "class_label": 1 if is_melanoma[i] else 0,
                "attribute_label": concepts[i],
            })
        return records

    splits = {"train": build("train"), "val": build("valid"), "test": build("test")}
    write_splits(root, splits)
    print(f"[Derm7pt] wrote splits to {root}: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    return root
