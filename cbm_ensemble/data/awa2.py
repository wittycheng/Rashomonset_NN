"""Animals with Attributes 2 (AwA2): 50 classes, 85 class-level attributes.

If the raw data is missing it is downloaded from the official mirror
(``AwA2-data.zip`` is about 13 GB). Expected extracted layout::

    <data_dir>/classes.txt
    <data_dir>/predicate-matrix-binary.txt
    <data_dir>/Features/ResNet101/AwA2-filenames.txt
    <data_dir>/Features/ResNet101/AwA2-labels.txt
    <data_dir>/JPEGImages/<class name>/<file>.jpg

Attributes are defined per class, so every image of a class has the same
concept vector.
"""

from __future__ import annotations

import os
import shutil
import zipfile
from os.path import isdir, isfile, join

import numpy as np

from .base import split_50_25_25, splits_exist, write_splits

BASE_URL = "https://cvml.ista.ac.at/AwA2/"
ARCHIVES = ("AwA2-base.zip", "AwA2-features.zip", "AwA2-data.zip")
_INNER_DIR = "Animals_with_Attributes2"


def _download(url: str, target: str) -> None:
    import requests
    from tqdm import tqdm

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with open(target, "wb") as handle, tqdm(
            total=total, unit="B", unit_scale=True, unit_divisor=1024, desc=os.path.basename(target)
        ) as bar:
            for chunk in response.iter_content(chunk_size=1 << 16):
                handle.write(chunk)
                bar.update(len(chunk))
    if total and os.path.getsize(target) != total:
        os.remove(target)
        raise IOError(f"Incomplete download of {url}")


def _flatten(data_dir: str) -> None:
    """Move the contents of the archive's top-level folder up into ``data_dir``."""
    inner = join(data_dir, _INNER_DIR)
    if not isdir(inner):
        return
    for name in os.listdir(inner):
        destination = join(data_dir, name)
        if not os.path.exists(destination):
            shutil.move(join(inner, name), destination)
    try:
        os.rmdir(inner)
    except OSError:
        pass


def _is_extracted(data_dir: str) -> bool:
    return (
        isdir(join(data_dir, "JPEGImages"))
        and isfile(join(data_dir, "classes.txt"))
        and isfile(join(data_dir, "predicate-matrix-binary.txt"))
        and isfile(join(data_dir, "Features", "ResNet101", "AwA2-filenames.txt"))
    )


def _ensure_raw_data(data_dir: str) -> None:
    os.makedirs(data_dir, exist_ok=True)
    _flatten(data_dir)
    if _is_extracted(data_dir):
        return
    for name in ARCHIVES:
        archive = join(data_dir, name)
        if not isfile(archive):
            _download(BASE_URL + name, archive)
        with zipfile.ZipFile(archive, "r") as handle:
            handle.extractall(data_dir)
    _flatten(data_dir)
    if not _is_extracted(data_dir):
        raise FileNotFoundError(f"AwA2 files are still missing under {data_dir} after extraction.")


def setup(data_dir: str, seed: int = 42) -> str:
    """Create ``train/val/test.pkl`` in ``data_dir`` (downloading AwA2 if needed).

    Returns the directory that holds the split files.
    """
    data_dir = os.path.abspath(data_dir)
    if splits_exist(data_dir):
        return data_dir
    _ensure_raw_data(data_dir)

    with open(join(data_dir, "classes.txt")) as handle:
        id_to_name = dict(line.strip().split("\t") for line in handle if line.strip())

    features = join(data_dir, "Features", "ResNet101")
    with open(join(features, "AwA2-filenames.txt")) as handle:
        filenames = [line.strip() for line in handle if line.strip()]
    labels = np.loadtxt(join(features, "AwA2-labels.txt"), dtype=int)  # 1-based class ids
    class_attributes = np.loadtxt(join(data_dir, "predicate-matrix-binary.txt"), dtype=np.float32)

    samples = []
    for filename, label in zip(filenames, labels):
        class_index = int(label) - 1
        samples.append({
            "image_path": join(data_dir, "JPEGImages", id_to_name[str(int(label))], filename),
            "class_label": class_index,
            "attribute_label": class_attributes[class_index],
        })

    splits = split_50_25_25(samples, seed=seed)
    write_splits(data_dir, splits)
    print(f"[AwA2] wrote splits to {data_dir}: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    return data_dir
