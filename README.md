# Rashomon Slice for Concept Bottleneck Models

An implementation of the method from

> **Parameter-Efficient Construction of the Rashomon Slice for Concept Bottleneck Models**
> Shihan Feng\*, Cheng Zhang\*, Michael Xi, Ethan Hsu, Lesia Semenova, Chudi Zhong.
> *Transactions on Machine Learning Research*, 2026.
> [arXiv:2511.19636](https://arxiv.org/abs/2511.19636) · [OpenReview](https://openreview.net/forum?id=E8oetPdxH6)

packaged as an installable Python library with command-line tools, tests and
documentation.

## What it does

A Concept Bottleneck Model (CBM) classifies an image in two interpretable
steps: it first predicts human-understandable *concepts* ("has a striped
tail", "lives in water") and then predicts the class from those concepts alone.

For most datasets there is not one good CBM but many: models that are equally
accurate yet rely on different concepts. The set of all such near-optimal
models is the **Rashomon set**. It cannot be enumerated for neural networks, so
this package computes a **Rashomon slice**: a finite set of models that are
each accurate and are trained to differ from one another as much as they can in the
concepts they predict.

The slice is built in one training run:

- All models share a single pretrained backbone, which stays frozen. Each
  model owns only a small **LoRA adapter** inside the backbone, its concept
  heads and its concept-to-class classifier.
- A **diversity-aware minimax objective** minimises the worst model's class and
  concept losses, so every model stays accurate, while penalising the average
  similarity between the models' concept predictions.
- **Model-axis gradient checkpointing** (optional) keeps one model's
  activations in memory at a time, which lowers peak GPU memory (the paper
  reports a level close to that of training a single model).

What you get:

- **`cbm-train`** constructs a Rashomon slice, or trains one of the baselines
  it is compared against, through the same code path.
- **`cbm-eval`** reports each model's accuracy, how similar the models'
  predictions are (cosine similarity, CKA), and which concepts each model
  relies on (SHAP), including how many distinct concepts the slice covers.
- **Five datasets** prepared automatically (CUB-200-2011, AwA2, CIFAR-10,
  CelebA, Derm7pt) and a simple format for **your own dataset**.
- **Four backbones** (ViT-S/16, ViT-B/16, Swin-T, DINOv2-S) and a registry to
  add more.
- A Python API, SLURM job scripts, and a CPU-only test suite.

**A note on names.** The Python package is called `cbm_ensemble`, and the
code, logs and documentation call the set of jointly trained models an
*ensemble* and its models *members*. In the paper's terms these are the
Rashomon slice and the models in it. The slice is not meant to be averaged
into one predictor: each model stands on its own. The "ensemble accuracy"
that the tools print (accuracy of the averaged prediction) is reported for
reference only.

## Installation

Requires Python 3.10 or newer. A CUDA GPU is needed for real datasets; the toy
example below also runs on a CPU.

```bash
git clone https://github.com/wittycheng/Rashomonset_NN.git
cd Rashomonset_NN
conda create -n cbm-ensemble python=3.11 -y
conda activate cbm-ensemble

# 1. PyTorch for your CUDA version (https://pytorch.org/get-started/locally/), e.g. CUDA 11.8:
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
# 2. this package and its remaining dependencies
pip install -e .
```

`requirements.txt` lists the exact versions the package was tested with.
Pretrained backbones are downloaded from the Hugging Face Hub on first use.

## Quickstart (a few minutes)

No dataset download is needed: this builds a three-model slice on a small
synthetic dataset and evaluates it. The first run downloads the ViT-S/16
backbone (about 90 MB).

```bash
# 1. a synthetic dataset: 6 concepts, 4 classes
python scripts/make_toy_dataset.py --out /tmp/toy --n_attributes 6 --n_classes 4

# 2. train
cbm-train --exp Lora --dataname custom --data_dir /tmp/toy \
    --n_attributes 6 --n_classes 4 \
    --num_models 3 --epochs 3 --batch_size 16 --log_dir runs/toy

# 3. evaluate (reads the model description from runs/toy/config.json)
cbm-eval --log_dir runs/toy --shap_samples 20 --shap_nsamples 50
```

`runs/toy/` now contains the training log, the best checkpoint, one exported
adapter per model, and the evaluation tables. See
[what the output files mean](docs/user_guide.md#5-output-files). This run only
checks that everything works: three epochs on 64 images teach the models
nothing, so expect accuracies near chance (25% for four classes).

If the `cbm-train` command is not on your `PATH`, use
`python -m cbm_ensemble.cli.train` (and `python -m cbm_ensemble.cli.evaluate`).

## Constructing a Rashomon slice on a real dataset

Tell the package where datasets live, then name one. On first use the dataset
is prepared automatically (see [docs/datasets.md](docs/datasets.md) for what
each dataset needs on disk).

```bash
export CBM_DATA_ROOT=/path/to/datasets

cbm-train --exp Lora --dataname CUB --num_models 10 --log_dir runs/cub_lora
cbm-eval  --log_dir runs/cub_lora
```

`--num_models` is the size of the slice (*M* in the paper).

| `--dataname` | Dataset | Concepts | Classes | Raw data |
|---|---|---|---|---|
| `CUB` | CUB-200-2011 birds | 112 | 200 | download manually |
| `Awa2` | Animals with Attributes 2 | 85 | 50 | downloaded automatically (13 GB) |
| `cifar10` | CIFAR-10 with CLIP-derived concepts | 143 | 10 | downloaded automatically |
| `CelebA` | CelebA faces | 6 | 256 | downloaded automatically |
| `derm7pt` | Derm7pt skin lesions | 7 | 2 | download manually |
| `custom` | your own data | you choose | you choose | [split format](docs/datasets.md#custom-datasets) |

Of the paper's datasets, HAM10000 is not included in this package.

### Experiment types

`--exp` selects how the models are built and which objective trains them.

| `--exp` | Models | Objective | Role |
|---|---|---|---|
| `Lora` | shared frozen backbone + one LoRA adapter and heads per model | diversity-aware minimax | **the paper's method** |
| `Lora_random` | same as `Lora` | independent losses, no diversity term | ablation: the architecture without the diversity objective |
| `random` | one fully fine-tuned network per model | independent losses | the paper's *random initialization* baseline |
| `C2Y` | one shared concept encoder, one classifier per model | diversity on class predictions | the paper's *diverse ensemble* baseline |
| `X2C` | one fully fine-tuned network per model | diversity-aware minimax | ablation: the objective without parameter sharing |

The paper's *dropout* baseline is not included.

With ViT-S/16 and rank 8, each `Lora` model adds 230,400 adapter weights
(about 1% of the 21.7-million-weight backbone) plus its small heads. A
ten-model slice on CUB therefore trains about 3 million weights in total,
where `X2C` and `random` train ten networks of 21.7 million weights each.

The most used options (run `cbm-train --help` for all of them):

| Option | Default | Meaning |
|---|---|---|
| `--num_models` | 10 | number of models in the slice |
| `--lambda_c_acc` | 1 | weight of the concept terms relative to the class loss (λ) |
| `--lora_r`, `--lora_alpha` | 8, 16 | LoRA rank and scaling |
| `--alpha_min`, `--alpha_max` | 0.5, 1.0 | range of the adaptive diversity weight |
| `--gradient_checkpointing` | off | model-axis checkpointing: less GPU memory, more compute |
| `--vit_model_name` | ViT-S/16 | backbone |
| `--use_dora` | off | DoRA adapters instead of LoRA |
| `--lr`, `--batch_size`, `--epochs`, `--patience` | 1e-4, 64, 500, 30 | optimisation and early stopping |
| `--resume` | off | continue an interrupted run |

## Analysing the slice

```bash
cbm-eval --log_dir runs/cub_lora                 # everything
cbm-eval --log_dir runs/cub_lora --task accuracy # or: similarity, shap
```

| Task | Question it answers | Main output |
|---|---|---|
| `accuracy` | Is every model in the slice accurate, on classes and on concepts? | `accuracy_*.csv`, `dataset_accuracy.txt` |
| `similarity` | Do the models predict the same things? (cosine similarity, disagreement rate, CKA of concept representations) | `similarity_analysis_results.txt`, `similarity_summary.json` |
| `shap` | Do the models rely on the same concepts? (SHAP similarity, and concept coverage: the size of the union of the models' top-10 concepts) | `concept_importance.csv`, `VI_cosine_similarity_children*.txt`, `top_features_children.txt` |

Lower similarity at equal accuracy means a more informative slice.

## Running on a SLURM cluster

```bash
export CBM_DATA_ROOT=/path/to/datasets
EXP=Lora DATA_NAME=CUB sbatch scripts/train.sbatch
LOG_DIR=runs/Lora/CUB_lambda1_10m_seed1 sbatch scripts/evaluate.sbatch
```

The scripts are written for UNC Longleaf; edit the `#SBATCH` lines and module
names for other clusters.

## Documentation

| Document | For | Contents |
|---|---|---|
| [docs/user_guide.md](docs/user_guide.md) | users | concepts, every command-line option, output files, resuming, own datasets, Python API, troubleshooting |
| [docs/datasets.md](docs/datasets.md) | users | how to obtain and lay out each dataset; the custom-dataset format |
| [docs/developer_guide.md](docs/developer_guide.md) | developers | architecture, module map, objectives, checkpoint format, how to add datasets / backbones / architectures / evaluation tasks, testing |
| [CONTRIBUTING.md](CONTRIBUTING.md) | developers | development setup and change checklist |
| [CHANGELOG.md](CHANGELOG.md) | both | release notes, and differences from the research code this package grew out of |

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite needs no GPU, no dataset and no network access: it uses tiny randomly
initialised backbones and the synthetic dataset, and finishes in under a minute.

## Repository layout

```
cbm_ensemble/
  config.py        experiment presets, data-root resolution
  data/            dataset preparation, split format, loaders, registry
  models/          backbones, the ConceptEnsemble interface, architectures
  training/        objectives, epoch loop, trainer
  evaluation/      accuracy, similarity, SHAP concept importance
  cli/             cbm-train and cbm-eval
scripts/           toy-dataset generator, SLURM job scripts
tests/             unit and end-to-end tests
docs/              user guide, dataset guide, developer guide
```

## Citation

If you use this code, please cite the paper:

```bibtex
@article{feng2026rashomonslice,
  title   = {Parameter-Efficient Construction of the Rashomon Slice for Concept Bottleneck Models},
  author  = {Feng, Shihan and Zhang, Cheng and Xi, Michael and Hsu, Ethan and Semenova, Lesia and Zhong, Chudi},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=E8oetPdxH6}
}
```

## Background and credits

This package is an engineered, documented and tested consolidation of the core
of the research code behind the paper; [CHANGELOG.md](CHANGELOG.md) lists what
was kept and what changed. The research code released with the paper is at
[ShihanF0/CBM-Rashomon-Slice](https://github.com/ShihanF0/CBM-Rashomon-Slice).

It builds on the following work.

- Rashomon sets: Semenova et al., 2022.
- Concept Bottleneck Models: Koh et al., ICML 2020. The 112-attribute CUB
  subset follows that paper.
- LoRA: Hu et al., ICLR 2022. DoRA: Liu et al., ICML 2024. Adapters are
  implemented with the Hugging Face `peft` library.
- LoRA-Ensemble: Mühlematter et al., arXiv:2405.14438, which shares a frozen
  backbone across LoRA members in the same way.
- CIFAR-10 concept vocabulary: Label-free CBM, Oikarinen et al., ICLR 2023.
- CelebA concept task: Concept Embedding Models, Espinosa Zarlenga et al.,
  NeurIPS 2022.
- CKA: Kornblith et al., ICML 2019. SHAP: Lundberg and Lee, NeurIPS 2017.

## License

Released under the [MIT License](LICENSE). The datasets and pretrained
backbones the package downloads are covered by their own licences.
