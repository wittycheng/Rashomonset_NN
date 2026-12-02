"""CIFAR-10 with CLIP-derived concept labels: 10 classes, 143 concepts.

CIFAR-10 has no human concept annotations. Following Label-free CBM
(Oikarinen et al., ICLR 2023) the concept vocabulary is their filtered
CIFAR-10 concept set, and an image is labelled positive for a concept when
CLIP scores the text "<concept>" above "not <concept>".

Setup downloads CIFAR-10, the concept list and the CLIP model, then writes the
images as PNG files. A GPU is recommended; it runs once.

Files created under ``data_dir``::

    cifar10/                      raw CIFAR-10, concept list and cached CLIP labels
    images/<split>/<index>.png    exported images
    train.pkl, val.pkl, test.pkl
"""

from __future__ import annotations

import os
from os.path import isfile, join

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from .base import splits_exist, write_splits

CONCEPT_LIST_URL = (
    "https://raw.githubusercontent.com/Trustworthy-ML-Lab/Label-free-CBM/main/"
    "data/concept_sets/cifar10_filtered.txt"
)
CLIP_MODEL = "openai/clip-vit-base-patch32"


def _concept_list(raw_dir: str):
    path = join(raw_dir, "cifar10_filtered.txt")
    if not isfile(path):
        import requests

        response = requests.get(CONCEPT_LIST_URL, timeout=30)
        response.raise_for_status()
        with open(path, "wb") as handle:
            handle.write(response.content)
    with open(path, "r") as handle:
        return [line.strip() for line in handle if line.strip()]


def _images_only(batch):
    """Collate function: keep the PIL images, drop the labels."""
    return [image for image, _ in batch]


def _clip_concept_labels(raw_dir: str, train: bool, concepts) -> torch.Tensor:
    """Boolean matrix ``[n_images, n_concepts]`` of CLIP concept decisions (cached on disk)."""
    import torchvision
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

    tag = "train" if train else "test"
    cache = join(raw_dir, f"cifar10_{tag}_all_concept_labels.pt")
    if isfile(cache):
        return torch.load(cache)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL)
    processor = CLIPImageProcessor.from_pretrained(CLIP_MODEL)
    model = CLIPModel.from_pretrained(CLIP_MODEL).to(device).eval()

    prompts = list(concepts) + [f"not {c}" for c in concepts]
    with torch.no_grad():
        tokens = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
        text = torch.nn.functional.normalize(model.get_text_features(**tokens), dim=-1)

    dataset = torchvision.datasets.CIFAR10(root=raw_dir, train=train, download=True)
    loader = DataLoader(dataset, batch_size=512, shuffle=False, num_workers=4, collate_fn=_images_only)
    flags = []
    with torch.no_grad():
        for images in tqdm(loader, desc=f"CLIP concepts ({tag})"):
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            image = torch.nn.functional.normalize(model.get_image_features(pixel_values=pixels), dim=-1)
            similarity = (image @ text.T).view(len(images), 2, len(concepts))
            flags.append((similarity.argmax(dim=1) == 0).cpu())  # True where "<concept>" wins
    labels = torch.cat(flags, dim=0)
    torch.save(labels, cache)
    return labels


def setup(data_dir: str, seed: int = 42) -> str:
    """Create ``train/val/test.pkl`` and the exported images in ``data_dir``.

    The 60,000 CIFAR-10 images (official train + test) are pooled and split
    50/25/25 with class stratification. Returns the split directory.
    """
    import torchvision
    from tqdm import tqdm

    data_dir = os.path.abspath(data_dir)
    if splits_exist(data_dir):
        return data_dir

    raw_dir = join(data_dir, "cifar10")
    os.makedirs(raw_dir, exist_ok=True)
    concepts = _concept_list(raw_dir)
    labels_train = _clip_concept_labels(raw_dir, True, concepts)
    labels_test = _clip_concept_labels(raw_dir, False, concepts)

    train_set = torchvision.datasets.CIFAR10(root=raw_dir, train=True, download=True)
    test_set = torchvision.datasets.CIFAR10(root=raw_dir, train=False, download=True)
    targets = np.concatenate([np.array(train_set.targets), np.array(test_set.targets)])
    indices = np.arange(len(targets))

    train_idx, rest_idx = train_test_split(indices, test_size=0.5, stratify=targets, random_state=seed)
    val_idx, test_idx = train_test_split(rest_idx, test_size=0.5, stratify=targets[rest_idx], random_state=seed)

    splits = {}
    for name, split_indices in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        image_dir = join(data_dir, "images", name)
        os.makedirs(image_dir, exist_ok=True)
        records = []
        for index in tqdm(split_indices, desc=f"Writing {name}"):
            index = int(index)
            if index < len(train_set):
                image, label = train_set[index]
                concept = labels_train[index]
            else:
                image, label = test_set[index - len(train_set)]
                concept = labels_test[index - len(train_set)]
            path = join(image_dir, f"{index:06d}.png")
            image.save(path)
            records.append({
                "image_path": path,
                "class_label": int(label),
                "attribute_label": concept.to(torch.int).tolist(),
            })
        splits[name] = records

    write_splits(data_dir, splits)
    print(f"[CIFAR-10] wrote splits to {data_dir}: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    return data_dir
