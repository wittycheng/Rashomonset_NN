"""Dataset-independent pieces of the data pipeline.

Every dataset is stored on disk in the same *split format*: three pickle files
``train.pkl``, ``val.pkl`` and ``test.pkl`` in the dataset directory, each
holding a list of records::

    {"image_path": str, "class_label": int, "attribute_label": sequence of 0/1}

``image_path`` may be absolute, or relative to the dataset directory.
The per-dataset modules only differ in how they *produce* these files; reading
them is done here.
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, List, Mapping, Optional, Sequence

import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

SPLITS = ("train", "val", "test")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

Record = Dict[str, object]


class ConceptDataset(Dataset):
    """Images with a class label and a binary concept (attribute) vector.

    Each item is a dict with keys ``img`` (float tensor ``[3, H, W]``),
    ``class_label`` (long scalar) and ``attribute_label`` (float tensor
    ``[n_attributes]``).
    """

    def __init__(self, records: Sequence[Record], transform=None, root: Optional[str] = None):
        self.records = records
        self.transform = transform if transform is not None else transforms.ToTensor()
        self.root = root

    def __len__(self) -> int:
        return len(self.records)

    def _image_path(self, record: Record) -> str:
        # 'img_path' is accepted for split files written by older code.
        path = record.get("image_path", record.get("img_path"))
        if path is None:
            raise KeyError("A record must contain 'image_path'.")
        if not os.path.isabs(path) and self.root is not None:
            path = os.path.join(self.root, path)
        return path

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        record = self.records[index]
        image = Image.open(self._image_path(record)).convert("RGB")
        return {
            "img": self.transform(image),
            "class_label": torch.tensor(record["class_label"], dtype=torch.long),
            "attribute_label": torch.as_tensor(record["attribute_label"], dtype=torch.float32),
        }


def build_transform(is_training: bool, resolution: int = 224,
                    color_jitter: Optional[Mapping[str, object]] = None):
    """Image transform used by all datasets.

    Training: random resized crop, colour jitter, horizontal flip.
    Evaluation: resize then centre crop. Both normalise with ImageNet statistics.
    ``color_jitter`` holds keyword arguments for ``torchvision.transforms.ColorJitter``.
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if is_training:
        return transforms.Compose([
            transforms.RandomResizedCrop(resolution, scale=(0.8, 1.0)),
            transforms.ColorJitter(**dict(color_jitter or {})),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    resize = int(round(resolution * 256 / 224))
    return transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(resolution),
        transforms.ToTensor(),
        normalize,
    ])


def read_split(data_dir: str, split: str) -> List[Record]:
    """Load the list of records for one split of the dataset in ``data_dir``."""
    path = os.path.join(data_dir, f"{split}.pkl")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Split file not found: {path}. Prepare the dataset first (see docs/datasets.md)."
        )
    with open(path, "rb") as handle:
        return pickle.load(handle)


def write_splits(data_dir: str, splits: Mapping[str, Sequence[Record]]) -> None:
    """Write ``{split: records}`` as ``<split>.pkl`` files into ``data_dir``."""
    os.makedirs(data_dir, exist_ok=True)
    for name, records in splits.items():
        with open(os.path.join(data_dir, f"{name}.pkl"), "wb") as handle:
            pickle.dump(list(records), handle)


def splits_exist(data_dir: str) -> bool:
    """True when all three split files are present in ``data_dir``."""
    return all(os.path.isfile(os.path.join(data_dir, f"{s}.pkl")) for s in SPLITS)


def split_50_25_25(samples: Sequence[Record], seed: int = 42,
                   fallback_unstratified: bool = False) -> Dict[str, List[Record]]:
    """Class-stratified split into train (50%), val (25%) and test (25%).

    With ``fallback_unstratified`` a plain random split is used when
    stratification is impossible (a class with too few samples).
    """

    def _split(items):
        labels = [item["class_label"] for item in items]
        try:
            return train_test_split(items, test_size=0.5, random_state=seed, stratify=labels)
        except ValueError:
            if not fallback_unstratified:
                raise
            print("Warning: stratified split failed; falling back to a random split.")
            return train_test_split(items, test_size=0.5, random_state=seed)

    train, rest = _split(list(samples))
    val, test = _split(rest)
    return {"train": train, "val": val, "test": test}


def make_loader(data_dir: str, split: str, batch_size: int, is_training: bool,
                resolution: int = 224, num_workers: int = 4,
                color_jitter: Optional[Mapping[str, object]] = None) -> DataLoader:
    """Build a ``DataLoader`` for one split.

    ``is_training`` selects augmentation, shuffling and ``drop_last``; pass
    ``False`` to iterate the training split deterministically for evaluation.
    """
    dataset = ConceptDataset(
        read_split(data_dir, split),
        transform=build_transform(is_training, resolution, color_jitter),
        root=data_dir,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_training,
        drop_last=is_training,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
