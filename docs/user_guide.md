# User guide

This guide explains how to train and evaluate ensembles with `cbm-train` and
`cbm-eval`, what every option does, and how to read the files they produce.
For installation and a two-minute example, start with the
[README](../README.md). For obtaining datasets see [datasets.md](datasets.md).

Contents

1. [What the software does](#1-what-the-software-does)
2. [Before you start](#2-before-you-start)
3. [Training: `cbm-train`](#3-training-cbm-train)
4. [Evaluation: `cbm-eval`](#4-evaluation-cbm-eval)
5. [Output files](#5-output-files)
6. [Common tasks](#6-common-tasks)
7. [Using the package from Python](#7-using-the-package-from-python)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. What the software does

### Concept bottleneck models

A concept bottleneck model (CBM) is an image classifier made of two parts:

- **X → C**: an image encoder that predicts a vector of binary *concepts*
  (for a bird: "has a hooked bill", "has white wings", ...).
- **C → Y**: a small classifier that predicts the class from the concept
  predictions and nothing else.

Because the class decision passes through the concepts, you can inspect which
concepts a prediction relied on. Training needs images that are annotated with
both a class label and a concept vector.

### Ensembles of CBMs

For most datasets there is not one good CBM but many: models that are equally
accurate yet rely on different concepts. This package trains several CBMs
(the *members* of an *ensemble*) together and, with the diversity objective,
rewards each member for making concept predictions that differ from the other
members' while staying accurate. The ensemble's class prediction is the average
of the members' class scores.

### Five experiment types

An experiment type (`--exp`) fixes how the members are built and how they are
trained.

| `--exp` | How members are built | How they are trained |
|---|---|---|
| `Lora` | All members share one pretrained backbone whose weights stay frozen. Each member owns a small LoRA adapter inside the backbone, one head per concept, and a C → Y classifier. | Diversity objective on concept predictions. |
| `Lora_random` | As `Lora`. | Each member minimises its own loss; nothing ties the members together except the shared frozen backbone. |
| `X2C` | Each member is a complete network of its own (backbone, concept heads, classifier); all weights are fine-tuned. | Diversity objective on concept predictions. |
| `random` | As `X2C`. | Independently: the classic deep ensemble. |
| `C2Y` | A single X → C encoder is shared; each member only has its own C → Y classifier. | Diversity objective on class predictions (the concept predictions are identical by construction). |

`Lora` is the method this package was written for. `X2C` and `random` cost as
much memory and compute as training `--num_models` full networks. `Lora`
reaches the same kind of ensemble while training only the adapters and heads
(for ViT-S/16 with rank 8: 230,400 adapter weights per member, about 1% of the
backbone).

### The diversity objective in one paragraph

Per batch, each member has a class loss, a concept loss and a *diversity*
value: one minus its average cosine similarity to the other members'
predictions (0 means "identical to the others"). The diversity objective
minimises the *worst* member's class loss and concept loss, minus `alpha` times
the mean diversity. `alpha` is not set by hand. After every step it is
recomputed from how large the gradients on the concept heads are, and always
lies between `--alpha_min` and `--alpha_max`. `--lambda_c_acc` balances the
concept terms against the class loss. The exact formulas are in the
[developer guide](developer_guide.md#3-training-objectives).

---

## 2. Before you start

**Hardware.** Real datasets need a CUDA GPU; the toy dataset also runs on a
CPU. Memory use depends strongly on the experiment type: `Lora` and
`Lora_random` keep one backbone in GPU memory, `X2C` and `random` keep
`--num_models` of them. If a run does not fit, use
`--gradient_checkpointing`, a smaller `--batch_size` or fewer members. Every
epoch's peak GPU memory is printed in `log.txt`, so a one-epoch trial run
tells you what a configuration needs.

**Data root.** Each dataset lives in its own folder below one *data root*.
Set it once per shell, or pass `--data_root` on every command:

```bash
export CBM_DATA_ROOT=/path/to/datasets
```

**Pretrained backbones** are downloaded from the Hugging Face Hub the first
time they are used and cached in `~/.cache/huggingface` (change the location
with the `HF_HOME` environment variable). On a compute node without internet
access, run any short training once on a login node to fill the cache, then set
`HF_HUB_OFFLINE=1` in your job.

---

## 3. Training: `cbm-train`

```bash
cbm-train --exp Lora --dataname CUB --log_dir runs/cub_lora
```

Three options are required: `--exp`, `--dataname` and `--log_dir`. Training
runs until the validation loss has not improved for `--patience` epochs or
`--epochs` is reached. After every epoch the current state is saved, and
whenever the validation loss improves the weights are also saved as the *best
model*, which is what `cbm-eval` uses.

### Run options

| Option | Default | Description |
|---|---|---|
| `--exp` | required | Experiment type: `Lora`, `Lora_random`, `X2C`, `random` or `C2Y`. |
| `--log_dir` | required | Output directory. Created if missing. An existing log is overwritten unless `--resume` is given. |
| `--seed` | 1 | Random seed for weight initialisation and data order. |
| `--device` | auto | `cuda`, `cuda:1`, `cpu`, ... Default: the GPU if one is available. |

### Data options

| Option | Default | Description |
|---|---|---|
| `--dataname` | required | `CUB`, `Awa2`, `cifar10`, `CelebA`, `derm7pt` or `custom`. |
| `--data_root` | `$CBM_DATA_ROOT` | Directory that contains the dataset folders. |
| `--data_dir` | dataset's standard folder | Dataset folder; absolute, or relative to the data root. Required for `custom`. |
| `--n_attributes` | from the dataset | Number of concepts. Required for `custom`. |
| `--n_classes` | from the dataset | Number of classes. Required for `custom`. |
| `--batch_size` | 64 | Mini-batch size. |
| `--num_workers` | 4 | Data-loading processes. Use `0` to load in the main process. |
| `--resolution` | 224 | Input image size in pixels. The built-in backbones expect 224. |

### Model options

| Option | Default | Description |
|---|---|---|
| `--num_models` | 10 | Number of ensemble members. |
| `--vit_model_name` | `timm/vit_small_patch16_224.augreg_in21k_ft_in1k` | Backbone. Also built in: `google/vit-base-patch16-224`, `microsoft/swin-tiny-patch4-window7-224`, `facebook/dinov2-small`. |
| `--expand_dim` | 0 | Width of a hidden layer in the concept heads and the classifier. `0` makes them linear, which keeps the C → Y step easiest to interpret. |
| `--lora_r` | 8 | LoRA rank: the size of each adapter (`Lora`, `Lora_random`). |
| `--lora_alpha` | 16 | LoRA scaling factor; the adapter's contribution is scaled by `lora_alpha / lora_r`. |
| `--lora_dropout` | 0.1 | Stored in the adapter configuration. It currently has no effect on training (see the [developer guide](developer_guide.md#8-known-quirks)). |
| `--use_dora` | off | Use DoRA (weight-decomposed) adapters instead of plain LoRA. |
| `--freeze_backbone` | off | `X2C`, `random`, `C2Y` only: keep backbone weights fixed and train only the heads. |
| `--gradient_checkpointing` | off | `Lora`, `Lora_random`, `X2C`, `random`: lower peak GPU memory at the cost of extra compute. Results are unchanged. |

### Objective options

| Option | Default | Description |
|---|---|---|
| `--lambda_c_acc` | 1 | Weight of the concept terms relative to the class loss. Larger values favour concept accuracy. |
| `--alpha_min` | 0.5 | Lower bound of the adaptive diversity weight (`Lora`, `X2C`, `C2Y`). |
| `--alpha_max` | 1.0 | Upper bound of the adaptive diversity weight. Set both bounds to the same value for a fixed weight. |
| `--lambda_concept_l1` | 0 | Strength of an L1 penalty on predicted concept probabilities (few active concepts). |
| `--lambda_weight_l1` | 0 | Strength of an L1 penalty on the C → Y weights (each class depends on few concepts). |

### Optimisation options

| Option | Default | Description |
|---|---|---|
| `--epochs`, `-e` | 500 | Maximum number of epochs. |
| `--lr` | 1e-4 | Adam learning rate. |
| `--weight_decay` | 0 | Adam weight decay. |
| `--scheduler_step` | 10 | The learning rate is multiplied by `--scheduler_gamma` every this many epochs. |
| `--scheduler_gamma` | 0.9 | Learning-rate decay factor. |
| `--patience` | 30 | Stop when the validation criterion has not improved for this many epochs. |
| `--acc_earlystop` | off | Use validation *ensemble accuracy* (instead of validation loss) to pick the best epoch and to stop. |
| `--test_folds` | 3 | The test split is cut into this many parts to report mean ± standard deviation. |

### Checkpoint options

| Option | Default | Description |
|---|---|---|
| `--resume` | off | Continue from the last finished epoch found in `--checkpoint_path`. Starts from scratch if there is none. |
| `--checkpoint_path` | `--log_dir` | Directory to resume from. |
| `--save_traj` | off | Also keep the weights of epochs 1, 11, 21, ... as `epoch<N>_model.pth`. |

### Weights & Biases (optional)

Install the extra (`pip install -e ".[wandb]"`), log in once with
`wandb login`, then add `--wandb`.

| Option | Default | Description |
|---|---|---|
| `--wandb` | off | Send per-epoch metrics to Weights & Biases. |
| `--wandb_project` | `$WANDB_PROJECT` or `cbm-ensemble` | Project name. |
| `--wandb_entity` | `$WANDB_ENTITY` | User or team name. |
| `--wandb_tags` | none | Extra tags, space separated. |
| `--wandb_notes` | empty | Free-form notes. |

---

## 4. Evaluation: `cbm-eval`

```bash
cbm-eval --log_dir runs/cub_lora
```

`cbm-eval` rebuilds the model from `runs/cub_lora/config.json`, loads
`best_model.pth` and runs the requested analyses. Results are written into the
run directory unless `--output_dir` is given.

| Option | Default | Description |
|---|---|---|
| `--log_dir` | required | Run directory written by `cbm-train`. |
| `--task` | `all` | `accuracy`, `similarity`, `shap` or `all`. |
| `--checkpoint` | `<log_dir>/best_model.pth` | Evaluate a different weights file, e.g. `checkpoint_model.pth` (last epoch) or an `epoch<N>_model.pth`. |
| `--output_dir` | `--log_dir` | Where to write the result files. |
| `--batch_size`, `-b` | 32 | Inference batch size. |
| `--num_workers` | 4 | Data-loading processes. |
| `--resolution` | 224 | Input image size; use the value the model was trained with. |
| `--device` | auto | Torch device. |
| `--folds` | 3 | Test folds for mean ± standard deviation (`accuracy`). |
| `--shap_samples` | 250 | Number of test images used by the SHAP analysis. |
| `--shap_nsamples` | 250 | Kernel SHAP evaluations per image. More is more precise and slower. |

Options that describe the run (`--exp`, `--dataname`, `--data_root`,
`--data_dir`, `--n_attributes`, `--n_classes`, `--num_models`,
`--vit_model_name`, `--expand_dim`, `--lora_r`, `--lora_alpha`, `--use_dora`)
are read from `config.json`. Pass one only to override the saved value, for
example `--data_root` after the data moved.

### The three tasks

**`accuracy`** measures, on the train, validation and test splits, each
member's class accuracy and concept accuracy and the ensemble's class
accuracy. Concept accuracy is the fraction of individual concept labels
predicted correctly. Test numbers are means over the test folds.

**`similarity`** compares every pair of members on the test split:

| Measure | Range | Reading |
|---|---|---|
| Cosine similarity of class scores | −1 to 1 | 1 = the two members score classes identically. |
| Hamming distance of predicted classes | 0 to 1 | Fraction of test images on which the two members predict different classes. |
| Cosine similarity of concept scores | −1 to 1 | 1 = identical concept predictions. |
| CKA of concept scores (linear and RBF kernel) | 0 to 1 | 1 = the two concept representations carry the same information up to rotation and scale. |

Lower similarity (higher Hamming distance) means a more diverse ensemble. The
concept-level measures are skipped for `C2Y`, whose members share their
concept predictions.

**`shap`** asks which concepts each member's classifier actually uses. For
each member it computes the mean absolute SHAP value of every concept
(Kernel SHAP on the member's C → Y classifier, over `--shap_samples` test
images), then compares these *importance vectors* between members by cosine
similarity: once over all concepts and once over the union of every member's
ten most important concepts. Low similarity means the members base their
decisions on different concepts.

SHAP is the slow task. Its cost grows with
`num_models × shap_samples × shap_nsamples`, and with many concepts each of
those evaluations is larger. Lower the two `--shap_*` options for a quick look.

---

## 5. Output files

### Written by `cbm-train`

| File | Content |
|---|---|
| `config.json` | Every option of the run, including the resolved dataset path and sizes and the package version. |
| `log.txt` | The configuration, parameter counts and one block of metrics per epoch (below). |
| `best_model.pth` | Weights of the best epoch for the whole ensemble (a PyTorch `state_dict`). |
| `lora_<i>/` | `Lora` and `Lora_random` only: member `i` on its own. `adapter_config.json` and `adapter_model.safetensors` hold its LoRA adapter in the Hugging Face PEFT format; `final_head.pth` holds its concept heads and classifier. Written at the best epoch. |
| `checkpoint_model.pth`, `checkpoint_optimizer.pt`, `checkpoint_scheduler.pt`, `checkpoint_misc.pt` | State after the last finished epoch, used by `--resume`. |
| `epoch<N>_model.pth` | With `--save_traj`: weights at epochs 1, 11, 21, ... |
| `summary.json` | Written when training ends: best epoch, best validation loss and accuracy, training time (of the last session, if the run was resumed), and the final epoch's metrics. |

One epoch in `log.txt` looks like this. The block is from the README's toy
quickstart (three members, shortened to the first), which is why the
accuracies are at chance level:

```
Epoch [3/3]:
  [Overall]  Train Loss: 1.5909, Train Ensemble Acc: 31.25%
  [Overall]  Val   Loss: 1.5698, Val   Ensemble Acc: 26.56%
  [Overall]  Test (3-fold) Loss: 1.5992 ± 0.0443, Ensemble Acc: 18.98% ± 12.72%
  [Info]     Best Val Epoch: 3, Best Val Loss: 1.5698, Best Val Ensemble Acc: 26.56%, Model Alpha: 0.5099, LR: 1.00e-04
  [Child 0] Train | T-Loss: 1.4054 Y-Loss: 1.3633 C-Loss: 0.7985 C-Div: 1.4880 | C-Acc: 49.74% Y-Acc: 28.12%
  [Child 0] Val   | T-Loss: 1.3957 Y-Loss: 1.4259 C-Loss: 0.7681 C-Div: 1.5653 | C-Acc: 51.30% Y-Acc: 23.44%
  [Child 0] Test  | T-Loss: 1.3674 Y-Loss: 1.4046 C-Loss: 0.7636 C-Div: 1.5706 | C-Acc: 47.96% Y-Acc: 28.28%
  ...
  [Timing]   Epoch: 2.0s (train only: 0.6s, 115.0 samples/s)  [Memory] Peak GPU: 2023 MB
New best model saved at epoch 3
```

| Field | Meaning |
|---|---|
| `Loss` on the `[Overall]` lines | Value of the training objective. With the diversity objective it contains the negative diversity term, so it is not comparable between experiment types. |
| `Ensemble Acc` | Class accuracy of the averaged prediction. |
| `Model Alpha` | Current adaptive diversity weight. |
| `T-Loss` | The member's own total: class loss + λ × concept loss (− α × diversity for diversity objectives). |
| `Y-Loss`, `C-Loss` | The member's class loss (cross-entropy) and concept loss (binary cross-entropy). |
| `C-Div` | The member's diversity, between 0 and 2: 0 = same predictions as the other members; larger = more different. |
| `C-Acc`, `Y-Acc` | The member's concept accuracy and class accuracy. |

### Written by `cbm-eval`

| Task | File | Content |
|---|---|---|
| `accuracy` | `dataset_accuracy.txt` | Readable report for the three splits. |
| | `accuracy_label.csv`, `accuracy_concept.csv` | One row per member; columns `train`, `eval` (validation), `test`; percent. |
| | `accuracy_ensemble.csv` | Ensemble accuracy per split. |
| | `accuracy_label_std.csv`, `accuracy_concept_std.csv`, `accuracy_ensemble_std.csv` | Standard deviation across test folds. |
| `similarity` | `similarity_analysis_results.txt` | The pairwise matrix and the mean ± std over member pairs for each measure. |
| | `similarity_summary.json` | The mean and std of each measure, for scripts. |
| `shap` | `concept_importance.csv` | Importance of every concept (rows) for every member (columns). |
| | `top_features_children.txt` | The ten most important concepts of each member. |
| | `VI_cosine_similarity_children.txt` | Cosine similarity between members' importance vectors, and its mean ± std. |
| | `VI_cosine_similarity_children_union_top10.txt` | The same, restricted to the union of the members' top-ten concepts. |

Concepts are identified by their index (0-based) in the dataset's concept
vector; [datasets.md](datasets.md) says where each dataset's concept names are
listed.

---

## 6. Common tasks

**Continue an interrupted run.** Repeat the command with `--resume`:

```bash
cbm-train --exp Lora --dataname CUB --log_dir runs/cub_lora --resume
```

Training continues after the last finished epoch with the optimizer state,
learning-rate schedule and best-model bookkeeping restored. Keep the other
options identical to the original command.

**Compare the method with its baselines.** Train the same configuration with
different `--exp` values, then compare `accuracy_ensemble.csv` and
`similarity_summary.json` across the run directories:

```bash
for exp in Lora Lora_random X2C random; do
  cbm-train --exp $exp --dataname CUB --num_models 10 --log_dir runs/cub_$exp
  cbm-eval --log_dir runs/cub_$exp
done
```

**Sparse models.** Add `--lambda_weight_l1 1e-4` (sparse concept-to-class
weights) or `--lambda_concept_l1 1e-2` (sparse concept activations) to any
experiment type. The values are starting points; tune them for your dataset.

**A different backbone.** `--vit_model_name facebook/dinov2-small` (or one of
the other built-in names). Adding a backbone that is not built in takes a few
lines of Python; see the
[developer guide](developer_guide.md#52-add-a-backbone).

**Your own dataset.** Produce three split files as described in
[datasets.md](datasets.md#custom-datasets), then:

```bash
cbm-train --exp Lora --dataname custom --data_dir /path/to/my_dataset \
    --n_attributes 40 --n_classes 12 --log_dir runs/mine
```

**Evaluate a run made with the original research code.** Such a run directory
has `best_model.pth` but no `config.json`, so describe the run on the command
line:

```bash
cbm-eval --log_dir /path/to/old_run --exp Lora --dataname Awa2 --num_models 10 \
    --lora_r 8 --lora_alpha 16 --output_dir results/old_run
```

**Run on a SLURM cluster.** Use [scripts/train.sbatch](../scripts/train.sbatch)
and [scripts/evaluate.sbatch](../scripts/evaluate.sbatch). Settings are passed
as environment variables, and anything after the script name is forwarded to
`cbm-train` / `cbm-eval`:

```bash
export CBM_DATA_ROOT=/path/to/datasets
EXP=Lora DATA_NAME=Awa2 LAMBDA=2 SEED=3 sbatch scripts/train.sbatch --use_dora
LOG_DIR=runs/Lora/Awa2_lambda2_10m_seed3 TASK=similarity sbatch scripts/evaluate.sbatch
```

---

## 7. Using the package from Python

Everything the command-line tools do is available as functions.

**Train and evaluate**

```python
from cbm_ensemble.cli.train import build_parser
from cbm_ensemble.training import train
from cbm_ensemble.evaluation import evaluate_run

args = build_parser().parse_args([
    "--exp", "Lora", "--dataname", "CUB", "--data_root", "/path/to/datasets",
    "--num_models", "5", "--log_dir", "runs/cub_lora5",
])
summary = train(args)                      # also written to runs/cub_lora5/summary.json
results = evaluate_run("runs/cub_lora5", tasks=["accuracy", "similarity"])
print(results["accuracy"]["test"]["ensemble"], results["similarity"]["concept_cosine"]["mean"])
```

**Load a trained ensemble and predict**

```python
import torch
from cbm_ensemble.evaluation import resolve_run_config
from cbm_ensemble.data import get_dataset_spec
from cbm_ensemble.models import build_model_from_args, load_weights

run = "runs/cub_lora5"
config = resolve_run_config(run)
spec = get_dataset_spec(config.dataname, config.n_attributes, config.n_classes)
model = build_model_from_args(config, spec.n_classes, spec.n_attributes)
load_weights(model, f"{run}/best_model.pth", map_location="cpu").eval()

images = torch.randn(2, 3, 224, 224)       # normalised image batch
with torch.no_grad():
    class_logits, concept_logits = model(images)   # two lists, one entry per member
ensemble_prediction = torch.stack(class_logits).mean(dim=0).argmax(dim=1)
concept_probabilities = torch.sigmoid(concept_logits[0])   # member 0
```

Use `cbm_ensemble.data.build_transform(is_training=False)` to preprocess PIL
images the way the evaluation code does.

---

## 8. Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| `'CUB' is a relative dataset directory, so a data root is required` | Set `CBM_DATA_ROOT` or pass `--data_root`, or give an absolute `--data_dir`. |
| `Split file not found: .../train.pkl` or `Cannot find CUB_200_2011 under ...` | The dataset is not where the package looks. Compare your folder with the layout in [datasets.md](datasets.md). |
| `A custom dataset requires --n_attributes and --n_classes` | Both must be given with `--dataname custom`. |
| `CUDA out of memory` | Lower `--batch_size`, add `--gradient_checkpointing`, or reduce `--num_models`. `X2C` and `random` need far more memory than `Lora`. |
| `Checkpoint ... does not match the model` in `cbm-eval` | The model was rebuilt with settings other than those used in training. This happens when `config.json` is missing or an override is wrong; check `--exp`, `--num_models`, `--vit_model_name`, `--lora_r`, `--use_dora`, `--expand_dim` and the dataset sizes. |
| `config.json not found or incomplete; please pass --exp, ...` | The run directory was not written by this package. Pass the listed options (see "Evaluate a run made with the original research code"). |
| The backbone download fails on a compute node | Download once on a node with internet access, then set `HF_HUB_OFFLINE=1`. |
| `MissingCUDAException: CUDA_HOME does not exist` when the first best model is saved | The optional `deepspeed` package is installed in your environment and cannot find the CUDA toolkit. Load your cluster's CUDA module (on Longleaf: `module load cuda/11.8`, as the provided job scripts do), set `CUDA_HOME`, or uninstall `deepspeed`. |
| Warning `Already found a peft_config attribute in the model` | Expected: it is printed once per additional LoRA adapter while the ensemble is built. |
| Errors mentioning `add_adapter`, `set_adapter` or `peft` after upgrading packages | The LoRA ensemble depends on specific `transformers` and `peft` releases. Reinstall the versions in `requirements.txt`. |
| `shap` task is very slow | Lower `--shap_samples` and `--shap_nsamples`; the cost is proportional to their product. |
| Results differ slightly between two identical runs | GPU arithmetic is not bit-reproducible by default. Seeds are fixed, so differences should be small. |
| Training stops long before `--epochs` | Early stopping: no validation improvement for `--patience` epochs. This is the intended way for runs to end. |
