"""CUB-200-2011 (Caltech-UCSD Birds): 200 classes, 112 selected attributes.

Expected raw layout (the official ``CUB_200_2011.tgz`` extracted)::

    <data_dir>/CUB_200_2011/images.txt
    <data_dir>/CUB_200_2011/image_class_labels.txt
    <data_dir>/CUB_200_2011/attributes/image_attribute_labels.txt
    <data_dir>/CUB_200_2011/images/...

``data_dir`` may also be the ``CUB_200_2011`` folder itself.
"""

from __future__ import annotations

import os
from collections import defaultdict
from os.path import exists, join
from typing import Optional, Sequence

from .base import split_50_25_25, splits_exist, write_splits

N_RAW_ATTRIBUTES = 312

# 1-based ids of the 112 attributes kept after the standard CBM filtering
# (Koh et al., "Concept Bottleneck Models", ICML 2020).
_CONCEPTS_IN_USE = (
    1, 4, 6, 7, 10, 14, 15, 20, 21, 23, 25, 29, 30, 35, 36, 38, 40, 44, 45, 50,
    51, 53, 54, 56, 57, 59, 63, 64, 69, 70, 72, 75, 80, 84, 90, 91, 93, 99, 101,
    106, 110, 111, 116, 117, 119, 125, 126, 131, 132, 134, 145, 149, 151, 152,
    153, 157, 158, 163, 164, 168, 172, 178, 179, 181, 183, 187, 188, 193, 194,
    196, 198, 202, 203, 208, 209, 211, 212, 213, 218, 220, 221, 225, 235, 236,
    238, 239, 240, 242, 243, 244, 249, 253, 254, 259, 260, 262, 268, 274, 277,
    283, 289, 292, 293, 294, 298, 299, 304, 305, 308, 309, 310, 311,
)
KEEP_INDICES = [i - 1 for i in _CONCEPTS_IN_USE]


def _resolve_base(data_dir: str) -> str:
    for candidate in (data_dir, join(data_dir, "CUB_200_2011")):
        if exists(join(candidate, "images.txt")) and exists(join(candidate, "images")):
            return candidate
    raise FileNotFoundError(
        f"Cannot find CUB_200_2011 under {data_dir}. Expected {data_dir}/CUB_200_2011 "
        f"(or {data_dir} itself) to contain images.txt and images/."
    )


def _read_pairs(path: str):
    with open(path, "r") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield line.split()


def setup(data_dir: str, seed: int = 42, keep_indices: Optional[Sequence[int]] = KEEP_INDICES) -> str:
    """Create ``train/val/test.pkl`` in ``data_dir`` if they do not exist yet.

    ``keep_indices`` selects attribute columns (0-based); ``None`` keeps all 312.
    Returns the directory that holds the split files.
    """
    data_dir = os.path.abspath(data_dir)
    if splits_exist(data_dir):
        return data_dir

    base = _resolve_base(data_dir)
    id_to_path = {int(i): rel for i, rel in _read_pairs(join(base, "images.txt"))}
    id_to_class = {int(i): int(c) - 1 for i, c in _read_pairs(join(base, "image_class_labels.txt"))}

    attributes = defaultdict(lambda: [0] * N_RAW_ATTRIBUTES)
    for parts in _read_pairs(join(base, "attributes", "image_attribute_labels.txt")):
        image_id, attribute_id, present = int(parts[0]), int(parts[1]) - 1, int(parts[2])
        attributes[image_id][attribute_id] = present

    samples = []
    for image_id, rel in id_to_path.items():
        full = attributes[image_id]
        kept = full if keep_indices is None else [full[k] for k in keep_indices]
        samples.append({
            "image_path": join(base, "images", rel),
            "class_label": id_to_class[image_id],
            "attribute_label": kept,
        })

    splits = split_50_25_25(samples, seed=seed)
    write_splits(data_dir, splits)
    print(f"[CUB] wrote splits to {data_dir}: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    return data_dir
