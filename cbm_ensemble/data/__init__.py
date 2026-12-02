"""Dataset preparation and loading.

Public entry points:

* :func:`get_dataset_spec` - look up a dataset's sizes and setup routine.
* :func:`build_dataloaders` - return ``(train, val, test)`` loaders.
* :func:`make_toy_dataset` - write a small synthetic dataset.
"""

from .base import ConceptDataset, build_transform, make_loader, read_split, write_splits
from .registry import (
    CUSTOM,
    DATASETS,
    DatasetSpec,
    build_dataloaders,
    dataset_names,
    get_dataset_spec,
    prepare_dataset,
)
from .toy import make_toy_dataset

__all__ = [
    "CUSTOM",
    "DATASETS",
    "ConceptDataset",
    "DatasetSpec",
    "build_dataloaders",
    "build_transform",
    "dataset_names",
    "get_dataset_spec",
    "make_loader",
    "make_toy_dataset",
    "prepare_dataset",
    "read_split",
    "write_splits",
]
