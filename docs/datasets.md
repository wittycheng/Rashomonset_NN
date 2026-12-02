# Datasets

This page explains where the package expects each dataset, what is downloaded
for you and what you must download yourself, and how to use a dataset of your
own.

## How datasets are organised

All datasets live below one directory, the *data root*, which you name with
`--data_root` or the `CBM_DATA_ROOT` environment variable. Each dataset has a
standard folder name below it:

```
$CBM_DATA_ROOT/
  CUB/
  Awa2/
  annotated_cifar10_processed/
  CelebA/
  derm7pt/
```

To keep a dataset somewhere else, pass `--data_dir` with an absolute path (or a
path relative to the data root).

The first time a dataset is used, the package *prepares* it: it reads the raw
files, builds the train / validation / test split, and writes three files,
`train.pkl`, `val.pkl` and `test.pkl`, into the dataset folder. Later runs find
these files and start immediately. Preparation is deterministic (fixed seed
42), so two machines produce the same split from the same raw data.

| Dataset | `--dataname` | Concepts | Classes | Split | You must download |
|---|---|---|---|---|---|
| CUB-200-2011 | `CUB` | 112 | 200 | 50 / 25 / 25 %, stratified by class | the archive |
| Animals with Attributes 2 | `Awa2` | 85 | 50 | 50 / 25 / 25 %, stratified by class | nothing |
| CIFAR-10 | `cifar10` | 143 | 10 | 50 / 25 / 25 %, stratified by class | nothing |
| CelebA | `CelebA` | 6 | 256 | 50 / 25 / 25 % | nothing (see note) |
| Derm7pt | `derm7pt` | 7 | 2 | the dataset's official split | the archive |

Two things to know:

- **The split files store absolute image paths** (except for the toy dataset).
  If you move a dataset folder, delete its three `.pkl` files and let the
  package prepare it again; the split will be identical.
- **Check each dataset's licence** before use. The package downloads from the
  official sources but does not redistribute any data.

---

## CUB-200-2011

Bird photographs, 200 species, 11,788 images. Every image is annotated with
312 binary attributes; the package keeps the 112 attributes selected in the
Concept Bottleneck Models paper (Koh et al., 2020).

1. Download `CUB_200_2011.tgz` from the
   [dataset page](https://www.vision.caltech.edu/datasets/cub_200_2011/).
2. Extract it into the dataset folder:

   ```bash
   mkdir -p $CBM_DATA_ROOT/CUB
   tar -xzf CUB_200_2011.tgz -C $CBM_DATA_ROOT/CUB
   ```

Expected result:

```
$CBM_DATA_ROOT/CUB/
  attributes.txt
  CUB_200_2011/
    images.txt
    image_class_labels.txt
    attributes/image_attribute_labels.txt
    images/001.Black_footed_Albatross/....jpg
```

**Concept names.** `attributes.txt` lists the 312 attribute names with 1-based
ids. Concept index `k` in this package's outputs is attribute id
`_CONCEPTS_IN_USE[k]` in
[cbm_ensemble/data/cub.py](../cbm_ensemble/data/cub.py).

## Animals with Attributes 2 (AwA2)

Animal photographs, 50 species, 37,322 images, 85 attributes. Attributes are
defined per species, so all images of a species share one concept vector.

Nothing to do: on first use the package downloads `AwA2-base.zip`,
`AwA2-features.zip` and `AwA2-data.zip` (13 GB) from the
[official site](https://cvml.ista.ac.at/AwA2/) into `$CBM_DATA_ROOT/Awa2` and
extracts them. Allow about 30 GB of free space; the zip files can be deleted
afterwards. If you already have the extracted data, place it as follows and
nothing is downloaded:

```
$CBM_DATA_ROOT/Awa2/
  classes.txt
  predicates.txt
  predicate-matrix-binary.txt
  Features/ResNet101/AwA2-filenames.txt
  Features/ResNet101/AwA2-labels.txt
  JPEGImages/antelope/antelope_10001.jpg
```

(An `Animals_with_Attributes2/` folder containing these, as it comes out of
the zip files, is also recognised and flattened.)

**Concept names.** Line `k + 1` of `predicates.txt` names concept index `k`.

## CIFAR-10

60,000 small images in 10 classes. CIFAR-10 has no concept annotations, so
they are generated: the concept vocabulary is the 143-entry CIFAR-10 concept
set of Label-free CBM (Oikarinen et al., 2023), and an image is labelled
positive for a concept when the CLIP model scores the text "*concept*" higher
than "not *concept*" for it. These labels are machine-made and noisy; treat
concept accuracy on this dataset accordingly.

Nothing to do, but preparation takes a while and should run on a GPU: it
downloads CIFAR-10, the concept list and the CLIP model
`openai/clip-vit-base-patch32`, labels all images, and exports them as PNG
files. The official training and test images are pooled before splitting.

```
$CBM_DATA_ROOT/annotated_cifar10_processed/
  cifar10/                    raw data, concept list, cached CLIP labels
  images/{train,val,test}/    exported PNG files
  train.pkl  val.pkl  test.pkl
```

**Concept names.** Line `k + 1` of `cifar10/cifar10_filtered.txt` names
concept index `k`.

## CelebA

202,599 face photographs with 40 binary attributes. The task follows the
Concept Embedding Models benchmark (Espinosa Zarlenga et al., 2022): the eight
most balanced attributes are selected, the class is the 8-bit number they form
(256 classes), and only the first six are given to the model as concepts. The
concepts therefore do *not* fully determine the class; this is by design.

The package downloads the data through `torchvision`. That download uses
Google Drive, needs the `gdown` package (`pip install gdown`) and often fails
because of download quotas. In that case, download `img_align_celeba.zip` and
`list_attr_celeba.txt` from the
[CelebA page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) yourself and
arrange them like this:

```
$CBM_DATA_ROOT/CelebA/
  celeba/
    list_attr_celeba.txt
    img_align_celeba/000001.jpg
```

**Concept names.** Preparation prints the eight selected attribute names
(`[CelebA] selected attributes: [...]`); the first six are concept indices
0 to 5.

## Derm7pt

Dermoscopic images of skin lesions with the seven-point checklist criteria.
The task is nevus (class 0) against melanoma (class 1); cases with any other
diagnosis are left out. Each of the seven criteria becomes one concept:
0 when it is recorded as absent, 1 otherwise.

1. Request and download the dataset (`release_v0`) from the
   [Derm7pt page](https://derm.cs.sfu.ca/).
2. Extract it so that the dataset folder, or a `release_v0` folder inside it,
   contains `meta/` and `images/`:

```
$CBM_DATA_ROOT/derm7pt/
  meta/meta.csv
  meta/train_indexes.csv  meta/valid_indexes.csv  meta/test_indexes.csv
  images/...
```

The split files are written next to `meta/`.

**Concept names**, in order: pigment network, streaks, pigmentation,
regression structures, dots and globules, blue-whitish veil, vascular
structures.

---

## Custom datasets

Any image dataset with a class label and a binary concept vector per image can
be used. You provide three files in one folder:

```
my_dataset/
  train.pkl
  val.pkl
  test.pkl
```

Each file is a Python pickle of a **list of dictionaries**, one per image:

| Key | Type | Meaning |
|---|---|---|
| `image_path` | `str` | Path of the image file: absolute, or relative to the dataset folder. Any format Pillow can open. |
| `class_label` | `int` | Class index, from 0 to `n_classes − 1`. |
| `attribute_label` | list or array of 0/1 | Concept vector of length `n_attributes`, in the same concept order for every image. |

A minimal script that writes them:

```python
from cbm_ensemble.data import write_splits

def record(path, label, concepts):
    return {"image_path": path, "class_label": label, "attribute_label": concepts}

splits = {
    "train": [record("images/a.jpg", 0, [1, 0, 1]), record("images/b.jpg", 1, [0, 1, 1])],
    "val":   [record("images/c.jpg", 0, [1, 0, 0])],
    "test":  [record("images/d.jpg", 1, [0, 1, 0])],
}
write_splits("/path/to/my_dataset", splits)
```

Then train with the number of concepts and classes stated explicitly:

```bash
cbm-train --exp Lora --dataname custom --data_dir /path/to/my_dataset \
    --n_attributes 3 --n_classes 2 --log_dir runs/mine
```

Guidelines:

- Use relative `image_path` values if the folder may be moved or shared.
- Images are resized and cropped to `--resolution` (224) and normalised with
  ImageNet statistics; no preprocessing is needed on your side.
- Every class should appear in the training split. With training batches of
  `--batch_size` the last incomplete batch of an epoch is dropped, so the
  training split must contain at least `--batch_size` images.
- To see a complete, working example of the format, generate the synthetic
  dataset and inspect it:

  ```bash
  python scripts/make_toy_dataset.py --out /tmp/toy --n_attributes 6 --n_classes 4
  python -c "import pickle; print(pickle.load(open('/tmp/toy/train.pkl','rb'))[0])"
  ```

To make a new dataset a permanent, named option of `--dataname` (with
automatic preparation), see
[the developer guide](developer_guide.md#51-add-a-dataset).
