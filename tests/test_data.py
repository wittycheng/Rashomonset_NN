"""Data pipeline: split format, loaders, registry and the dataset setup routines.

The setup routines are exercised on miniature fake copies of the raw datasets
that follow the official directory layouts.
"""

import os
from collections import Counter

import numpy as np
import pytest
import torch
from PIL import Image

from cbm_ensemble.config import DATA_ROOT_ENV, resolve_data_dir
from cbm_ensemble.data import (
    DATASETS,
    build_dataloaders,
    build_transform,
    dataset_names,
    get_dataset_spec,
    make_loader,
    make_toy_dataset,
    read_split,
)
from cbm_ensemble.data import awa2, cub, derm7pt
from cbm_ensemble.data.base import split_50_25_25, splits_exist
from cbm_ensemble.data.toy import class_from_concepts

from .conftest import IMAGE_SIZE, N_ATTRIBUTES, N_CLASSES


def _save_image(path, size=16):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)).save(path)


# ----------------------------------------------------------------- toy / loaders
def test_toy_dataset_layout(toy_dir):
    assert splits_exist(toy_dir)
    records = read_split(toy_dir, "train")
    assert len(records) == 48
    record = records[0]
    assert set(record) == {"image_path", "class_label", "attribute_label"}
    assert not os.path.isabs(record["image_path"])  # relocatable
    assert len(record["attribute_label"]) == N_ATTRIBUTES
    assert 0 <= record["class_label"] < N_CLASSES
    assert record["class_label"] == class_from_concepts(np.array(record["attribute_label"]), N_CLASSES)


def test_toy_dataset_is_deterministic(tmp_path):
    a = make_toy_dataset(str(tmp_path / "a"), samples_per_split=4, image_size=16, seed=3)
    b = make_toy_dataset(str(tmp_path / "b"), samples_per_split=4, image_size=16, seed=3)
    assert read_split(a, "test") == read_split(b, "test")


def test_loader_batches(toy_dir):
    loader = make_loader(toy_dir, "train", batch_size=10, is_training=True,
                         resolution=IMAGE_SIZE, num_workers=0)
    batch = next(iter(loader))
    assert batch["img"].shape == (10, 3, IMAGE_SIZE, IMAGE_SIZE) and batch["img"].dtype == torch.float32
    assert batch["class_label"].shape == (10,) and batch["class_label"].dtype == torch.long
    assert batch["attribute_label"].shape == (10, N_ATTRIBUTES)
    assert len(loader) == 4  # 48 // 10, last incomplete batch dropped while training

    eval_loader = make_loader(toy_dir, "train", batch_size=10, is_training=False,
                              resolution=IMAGE_SIZE, num_workers=0)
    assert sum(b["img"].size(0) for b in eval_loader) == 48  # nothing dropped


def test_build_dataloaders_for_custom_dataset(toy_dir):
    spec = get_dataset_spec("custom", N_ATTRIBUTES, N_CLASSES)
    train, val, test = build_dataloaders(spec, toy_dir, 8, num_workers=0, resolution=IMAGE_SIZE)
    assert len(train.dataset) == len(val.dataset) == len(test.dataset) == 48


def test_missing_split_files_are_reported(tmp_path):
    spec = get_dataset_spec("custom", 3, 2)
    with pytest.raises(FileNotFoundError, match="train.pkl"):
        build_dataloaders(spec, str(tmp_path), 4)


def test_transforms_output_size():
    image = Image.new("RGB", (80, 50))
    for is_training in (True, False):
        assert build_transform(is_training, resolution=32)(image).shape == (3, 32, 32)


# -------------------------------------------------------------------- registry
def test_registry_contents():
    assert set(dataset_names()) == {"CUB", "Awa2", "cifar10", "CelebA", "derm7pt", "custom"}
    assert (DATASETS["CUB"].n_attributes, DATASETS["CUB"].n_classes) == (112, 200)
    assert (DATASETS["Awa2"].n_attributes, DATASETS["Awa2"].n_classes) == (85, 50)
    assert (DATASETS["cifar10"].n_attributes, DATASETS["cifar10"].n_classes) == (143, 10)
    assert (DATASETS["CelebA"].n_attributes, DATASETS["CelebA"].n_classes) == (6, 256)
    assert (DATASETS["derm7pt"].n_attributes, DATASETS["derm7pt"].n_classes) == (7, 2)


def test_get_dataset_spec():
    assert get_dataset_spec("CUB", n_attributes=312).n_attributes == 312  # override
    with pytest.raises(ValueError):
        get_dataset_spec("custom")
    with pytest.raises(KeyError):
        get_dataset_spec("imagenet")


def test_resolve_data_dir(tmp_path, monkeypatch):
    monkeypatch.delenv(DATA_ROOT_ENV, raising=False)
    assert resolve_data_dir("/abs/CUB") == "/abs/CUB"
    assert resolve_data_dir("CUB", str(tmp_path)) == os.path.join(str(tmp_path), "CUB")
    with pytest.raises(ValueError, match=DATA_ROOT_ENV):
        resolve_data_dir("CUB")
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path))
    assert resolve_data_dir("CUB") == os.path.join(str(tmp_path), "CUB")


def test_split_50_25_25_is_stratified():
    samples = [{"class_label": k % 4, "id": k} for k in range(80)]
    splits = split_50_25_25(samples, seed=0)
    assert [len(splits[s]) for s in ("train", "val", "test")] == [40, 20, 20]
    assert Counter(s["class_label"] for s in splits["train"]) == {0: 10, 1: 10, 2: 10, 3: 10}
    ids = [s["id"] for split in splits.values() for s in split]
    assert sorted(ids) == list(range(80))  # a partition


# ------------------------------------------------------------- dataset setups
def test_cub_setup(tmp_path):
    base = tmp_path / "CUB_200_2011"
    n_classes, per_class = 3, 8
    image_lines, label_lines, attribute_lines = [], [], []
    image_id = 0
    for c in range(1, n_classes + 1):
        for k in range(per_class):
            image_id += 1
            rel = f"{c:03d}.bird/img_{k}.jpg"
            _save_image(str(base / "images" / rel))
            image_lines.append(f"{image_id} {rel}")
            label_lines.append(f"{image_id} {c}")
            # attribute 1 (kept) is present for class 1 only; attribute 2 (dropped) always
            attribute_lines.append(f"{image_id} 1 {int(c == 1)} 4 0.0")
            attribute_lines.append(f"{image_id} 2 1 4 0.0")
    (base / "attributes").mkdir()
    (base / "images.txt").write_text("\n".join(image_lines) + "\n")
    (base / "image_class_labels.txt").write_text("\n".join(label_lines) + "\n")
    (base / "attributes" / "image_attribute_labels.txt").write_text("\n".join(attribute_lines) + "\n")

    split_dir = cub.setup(str(tmp_path))
    assert split_dir == str(tmp_path)
    sizes = {s: len(read_split(split_dir, s)) for s in ("train", "val", "test")}
    assert sizes == {"train": 12, "val": 6, "test": 6}
    for record in read_split(split_dir, "train"):
        assert len(record["attribute_label"]) == 112
        assert record["attribute_label"][0] == int(record["class_label"] == 0)
        assert sum(record["attribute_label"][1:]) == 0  # attribute 2 is not among the kept ones
        assert os.path.isfile(record["image_path"])
    assert cub.setup(str(tmp_path)) == split_dir  # second call is a no-op


def test_cub_setup_reports_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="CUB_200_2011"):
        cub.setup(str(tmp_path))


def test_awa2_setup_uses_existing_data_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(awa2, "_download", lambda *a, **k: pytest.fail("must not download"))
    inner = tmp_path / "Animals_with_Attributes2"  # as extracted from the official archives
    names = ["antelope", "bat"]
    (inner / "Features" / "ResNet101").mkdir(parents=True)
    (inner / "classes.txt").write_text("".join(f"     {i + 1}\t{n}\n" for i, n in enumerate(names)))
    np.savetxt(inner / "predicate-matrix-binary.txt", np.array([[1, 0, 1], [0, 1, 1]]), fmt="%d")
    filenames, labels = [], []
    for class_id, name in enumerate(names, start=1):
        for k in range(8):
            filename = f"{name}_{k}.jpg"
            _save_image(str(inner / "JPEGImages" / name / filename))
            filenames.append(filename)
            labels.append(class_id)
    (inner / "Features" / "ResNet101" / "AwA2-filenames.txt").write_text("\n".join(filenames) + "\n")
    np.savetxt(inner / "Features" / "ResNet101" / "AwA2-labels.txt", np.array(labels), fmt="%d")

    split_dir = awa2.setup(str(tmp_path))
    records = read_split(split_dir, "train") + read_split(split_dir, "val") + read_split(split_dir, "test")
    assert len(records) == 16
    for record in records:
        assert os.path.isfile(record["image_path"])
        expected = [1, 0, 1] if record["class_label"] == 0 else [0, 1, 1]
        assert list(record["attribute_label"]) == expected  # class-level attributes


def test_derm7pt_setup(tmp_path):
    import pandas as pd

    root = tmp_path / "release_v0"
    rows = []
    diagnoses = ["melanoma (in situ)", "clark nevus", "basal cell carcinoma", "blue nevus",
                 "melanoma", "dermal nevus"]
    for k, diagnosis in enumerate(diagnoses):
        _save_image(str(root / "images" / "Abc" / f"img{k}.JPG"))
        row = {"diagnosis": diagnosis, "derm": f"abc/img{k}.jpg", "clinic": f"abc/img{k}.jpg"}
        row.update({column: "absent" for column in derm7pt.CONCEPT_COLUMNS})
        row["streaks"] = "irregular" if k % 2 == 0 else "absent"
        rows.append(row)
    (root / "meta").mkdir()
    pd.DataFrame(rows).to_csv(root / "meta" / "meta.csv", index=False)
    for split, indexes in (("train", [0, 1, 2]), ("valid", [3]), ("test", [4, 5])):
        pd.DataFrame({"indexes": indexes}).to_csv(root / "meta" / f"{split}_indexes.csv", index=False)

    split_dir = derm7pt.setup(str(tmp_path))
    assert split_dir == str(root)  # split files live next to the raw data
    train = read_split(split_dir, "train")
    assert [r["class_label"] for r in train] == [1, 0]  # carcinoma case dropped
    assert train[0]["attribute_label"].tolist() == [0, 1, 0, 0, 0, 0, 0]  # 'streaks' present
    assert os.path.isfile(train[0]["image_path"])  # resolved despite different letter case
    assert len(read_split(split_dir, "val")) == 1 and len(read_split(split_dir, "test")) == 2
