"""Registry of supported datasets and the function that builds their loaders.

To add a dataset, write a module with a ``setup(data_dir) -> split_dir``
function that produces the standard split files (see :mod:`.base`) and add a
:class:`DatasetSpec` entry to :data:`DATASETS`. See docs/developer_guide.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, Mapping, Optional, Tuple

from torch.utils.data import DataLoader

from . import awa2, celeba, cifar10, cub, derm7pt
from .base import make_loader, splits_exist

CUSTOM = "custom"


@dataclass(frozen=True)
class DatasetSpec:
    """Static description of a dataset.

    Attributes
    ----------
    name:
        Value accepted by ``--dataname``.
    n_attributes / n_classes:
        Size of the concept vector and number of class labels.
    default_dir:
        Sub-directory of the data root used when ``--data_dir`` is omitted.
    setup:
        Callable ``setup(data_dir) -> split_dir`` that creates the split files
        on first use; ``None`` when the user supplies them (custom datasets).
    color_jitter:
        Keyword arguments of the training-time ``ColorJitter`` augmentation.
    """

    name: str
    n_attributes: int
    n_classes: int
    default_dir: Optional[str] = None
    setup: Optional[Callable[[str], str]] = None
    color_jitter: Mapping[str, object] = field(default_factory=dict)


DATASETS: Dict[str, DatasetSpec] = {
    spec.name: spec
    for spec in (
        DatasetSpec("CUB", 112, 200, "CUB", cub.setup,
                    {"brightness": 32 / 255, "saturation": (0.5, 1.5)}),
        DatasetSpec("Awa2", 85, 50, "Awa2", awa2.setup),
        DatasetSpec("cifar10", 143, 10, "annotated_cifar10_processed", cifar10.setup),
        DatasetSpec("CelebA", 6, 256, "CelebA", celeba.setup),
        DatasetSpec("derm7pt", 7, 2, "derm7pt", derm7pt.setup),
    )
}


def dataset_names() -> Tuple[str, ...]:
    """Names accepted by ``--dataname`` (built-in datasets plus ``custom``)."""
    return tuple(DATASETS) + (CUSTOM,)


def get_dataset_spec(name: str, n_attributes: Optional[int] = None,
                     n_classes: Optional[int] = None) -> DatasetSpec:
    """Look up a dataset.

    For ``custom`` both sizes are required. For built-in datasets they are
    optional overrides (useful when the split files were generated with a
    different attribute subset).
    """
    if name == CUSTOM:
        if not n_attributes or not n_classes:
            raise ValueError("A custom dataset requires --n_attributes and --n_classes.")
        return DatasetSpec(CUSTOM, n_attributes, n_classes)
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Valid choices: {dataset_names()}")
    spec = DATASETS[name]
    if n_attributes:
        spec = replace(spec, n_attributes=n_attributes)
    if n_classes:
        spec = replace(spec, n_classes=n_classes)
    return spec


def prepare_dataset(spec: DatasetSpec, data_dir: str) -> str:
    """Make sure the split files exist and return the directory that holds them."""
    if spec.setup is not None:
        return spec.setup(data_dir)
    if not splits_exist(data_dir):
        raise FileNotFoundError(
            f"{data_dir} must contain train.pkl, val.pkl and test.pkl (see docs/datasets.md)."
        )
    return data_dir


def build_dataloaders(spec: DatasetSpec, data_dir: str, batch_size: int,
                      num_workers: int = 4, resolution: int = 224,
                      augment_train: bool = True) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Return ``(train, val, test)`` loaders, preparing the dataset on first use.

    With ``augment_train=False`` the training split is loaded like the others
    (no augmentation, no shuffling, no dropped batch), as needed for evaluation.
    """
    split_dir = prepare_dataset(spec, data_dir)
    common = dict(batch_size=batch_size, resolution=resolution, num_workers=num_workers,
                  color_jitter=spec.color_jitter)
    train = make_loader(split_dir, "train", is_training=augment_train, **common)
    val = make_loader(split_dir, "val", is_training=False, **common)
    test = make_loader(split_dir, "test", is_training=False, **common)
    return train, val, test
