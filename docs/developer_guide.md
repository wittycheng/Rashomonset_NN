# Developer guide

This guide is for people who maintain or extend the package. It explains how
the code is organised, the contracts between its parts, how to add things, and
the non-obvious decisions you need to know before changing existing code.
It assumes you have read the [user guide](user_guide.md) and know PyTorch.

Contents

1. [Architecture at a glance](#1-architecture-at-a-glance)
2. [Module map](#2-module-map)
3. [Training objectives](#3-training-objectives)
4. [Contracts](#4-contracts)
5. [Extending the package](#5-extending-the-package)
6. [How the LoRA ensemble works](#6-how-the-lora-ensemble-works)
7. [Testing](#7-testing)
8. [Known quirks](#8-known-quirks)
9. [Relation to the research code](#9-relation-to-the-research-code)
10. [Maintenance checklist](#10-maintenance-checklist)

---

## 1. Architecture at a glance

```
            cli/train.py                         cli/evaluate.py
                 |                                      |
                 v                                      v
        training/trainer.py                    evaluation/runner.py
        (data, model, optimiser,               (config.json -> model + weights,
         checkpoints, logging)                  then the requested tasks)
           |            |                         |        |          |
           v            v                         v        v          v
   data/registry   training/engine  <------  accuracy  similarity  importance
   (loaders)       run_epoch()                (reuses run_epoch)
                        |
                        v
                training/losses  ----->  models/base.ConceptEnsemble
                compute_losses()          ^         ^            ^
                update_alpha()            |         |            |
                                    LoraEnsemble  FullEnsemble  SharedEncoderEnsemble
                                          \         |            /
                                           models/backbones (registry)
```

Four ideas hold the design together:

1. **One model interface.** Training and evaluation only talk to
   `ConceptEnsemble` ([models/base.py](../cbm_ensemble/models/base.py)). An
   architecture that implements it works with every objective and every
   evaluation task.
2. **Experiment = architecture × objective.** The value of `--exp` is looked up
   in `EXPERIMENTS` ([config.py](../cbm_ensemble/config.py)) and yields an
   architecture name and an objective name. There is one epoch loop
   (`run_epoch`) and one loss function (`compute_losses`) for all of them.
3. **Registries instead of `if` chains.** Datasets (`DATASETS`), backbones
   (`register_backbone`) and experiments (`EXPERIMENTS`) are tables of small
   frozen dataclasses. Adding an entry is the normal way to extend the package.
4. **A run directory describes itself.** `cbm-train` writes `config.json`;
   `cbm-eval` rebuilds the model from it. No option has to be repeated at
   evaluation time.

Nothing in the package is machine specific: the only path it needs is the data
root, supplied by the user.

---

## 2. Module map

| Module | Responsibility | Main names |
|---|---|---|
| [config.py](../cbm_ensemble/config.py) | Experiment presets; data-root resolution; default backbone. | `ExperimentSpec`, `EXPERIMENTS`, `get_experiment`, `resolve_data_dir`, `DEFAULT_BACKBONE`, `DATA_ROOT_ENV` |
| [utils.py](../cbm_ensemble/utils.py) | Logging, metric helpers, seeding, device selection. | `Logger`, `AverageMeter`, `accuracy`, `binary_accuracy`, `set_seed`, `get_device`, `mean_std_offdiagonal` |
| [data/base.py](../cbm_ensemble/data/base.py) | The split-file format, the `Dataset`, transforms, loaders. Dataset independent. | `ConceptDataset`, `build_transform`, `read_split`, `write_splits`, `splits_exist`, `split_50_25_25`, `make_loader` |
| [data/registry.py](../cbm_ensemble/data/registry.py) | Table of datasets; builds the three loaders. | `DatasetSpec`, `DATASETS`, `get_dataset_spec`, `prepare_dataset`, `build_dataloaders` |
| `data/cub.py`, `awa2.py`, `cifar10.py`, `celeba.py`, `derm7pt.py` | One `setup(data_dir) -> split_dir` each: turn raw files into split files. | `setup` |
| [data/toy.py](../cbm_ensemble/data/toy.py) | Synthetic dataset for tests and the quickstart. | `make_toy_dataset` |
| [models/layers.py](../cbm_ensemble/models/layers.py) | Heads. | `MLP`, `FC` |
| [models/backbones.py](../cbm_ensemble/models/backbones.py) | Backbone registry; the X → C encoder for non-LoRA architectures. | `BackboneSpec`, `register_backbone`, `get_backbone`, `extract_features`, `ConceptEncoder` |
| [models/base.py](../cbm_ensemble/models/base.py) | The model interface. | `ConceptEnsemble` |
| [models/lora.py](../cbm_ensemble/models/lora.py) | Shared frozen backbone + per-member LoRA adapters. | `LoraEnsemble` |
| [models/full.py](../cbm_ensemble/models/full.py) | Independent networks; shared-encoder variant. | `CBMBranch`, `FullEnsemble`, `SharedEncoderEnsemble` |
| [models/factory.py](../cbm_ensemble/models/factory.py) | Build a model from options; load checkpoints, including legacy ones. | `build_model`, `build_model_from_args`, `load_weights`, `convert_legacy_state` |
| [training/losses.py](../cbm_ensemble/training/losses.py) | All loss terms, the adaptive weight. | `LossConfig`, `LossOutput`, `compute_losses`, `diversity_losses`, `update_alpha`, `alpha_from_avg_grad` |
| [training/engine.py](../cbm_ensemble/training/engine.py) | One pass over a loader, for training and evaluation. | `run_epoch`, `EpochMetrics` |
| [training/trainer.py](../cbm_ensemble/training/trainer.py) | The full training run: resume, model selection, early stopping, files. | `train`, `split_into_folds`, `loss_config_from_args` |
| [evaluation/runner.py](../cbm_ensemble/evaluation/runner.py) | Load a run and dispatch tasks. | `evaluate_run`, `resolve_run_config`, `TASKS` |
| [evaluation/accuracy.py](../cbm_ensemble/evaluation/accuracy.py) | Accuracy tables. | `evaluate_accuracy` |
| [evaluation/similarity.py](../cbm_ensemble/evaluation/similarity.py) | Pairwise member similarity, CKA. | `evaluate_similarity`, `prediction_similarity`, `cka` |
| [evaluation/importance.py](../cbm_ensemble/evaluation/importance.py) | SHAP concept importance. | `evaluate_concept_importance`, `member_concept_importance` |
| [cli/train.py](../cbm_ensemble/cli/train.py), [cli/evaluate.py](../cbm_ensemble/cli/evaluate.py) | Argument parsing only; they call `train` and `evaluate_run`. | `build_parser`, `main` |

Dependency direction: `cli` → `training` / `evaluation` → `models`, `data` →
`config`, `utils`. `evaluation` imports from `training` (it reuses `run_epoch`
and the file-name constants); `training` never imports from `evaluation`.

---

## 3. Training objectives

Notation for a batch: member `i` of `N` outputs class logits `y_i` and concept
logits `c_i`.

- `L_y(i)`: cross-entropy of `y_i` with the class labels.
- `L_c(i)`: binary cross-entropy (with logits) of `c_i` with the concept
  labels, averaged over all concepts and samples.
- `D(i) = 1 − mean_{j≠i} cos(p_i, sg(p_j))`: diversity of member `i`. `p` are
  concept logits or class logits depending on the architecture's
  `diversity_space`; the cosine is taken per sample and averaged over the
  batch; `sg` is stop-gradient, so member `i` is pushed away from the others
  but does not move them through this term.
- `λ` = `--lambda_c_acc`, `α` = the adaptive weight `model.alpha`.

| Objective | Used by | Minimised quantity |
|---|---|---|
| `diverse`, `diversity_space = "concepts"` | `Lora`, `X2C` | `max_i L_y(i) + λ · ( max_i L_c(i) − α · mean_i D(i) )` |
| `diverse`, `diversity_space = "labels"` | `C2Y` | `max_i L_y(i) + λ · max_i L_c(i) − α · mean_i D(i)` |
| `independent` | `Lora_random`, `random` | `Σ_i ( L_y(i) + λ · L_c(i) )` |

The `max` makes each step improve the currently worst member. It is
implemented as `torch.stack(losses).max()`, so the other members receive
gradients that are exactly zero (not `None`) for that term.

**Regularisers** (optional, any objective), each averaged over members:
`--lambda_concept_l1 · mean(sigmoid(c_i))` and
`--lambda_weight_l1 · Σ |W_i|` over the weight tensors of member `i`'s C → Y
classifier.

**Adaptive α.** After `backward()` and before `optimizer.step()`,
`update_alpha` computes `g`, the mean over the tensors returned by
`model.alpha_grad_parameters()` of each tensor's mean absolute gradient, and
sets

```
α = α_min + (α_max − α_min) · clamp(2 · (sigmoid(g) − 0.5), 0, 1)
```

So α is `α_min` when the concept heads receive no gradient and approaches
`α_max` as their gradients grow. The α used in a step's loss is the one
computed in the previous step. It is only updated under the `diverse`
objective, and only while training.

**Reported numbers.** `EpochMetrics.loss` is the minimised quantity. The
per-member "T-Loss" in the log is the member's own combination
(`L_y + λ(L_c − αD)` and so on); it is for monitoring and is not what is
back-propagated. Under `independent`, `D` is computed without gradient for
reporting only.

---

## 4. Contracts

### 4.1 `ConceptEnsemble`

```python
class ConceptEnsemble(nn.Module):
    shares_concepts: bool = False          # True: one X->C encoder for all members
    diversity_space: str = "concepts"      # or "labels"
    num_models: int
    alpha: nn.Parameter                    # created by self._register_alpha()

    def forward(self, x) -> tuple[list[Tensor], list[Tensor]]: ...
        # ([B, n_classes] per member, [B, n_attributes] per member), both logits
    def member_concepts(self, x, index) -> Tensor: ...      # [B, n_attributes]
    def member_classifier(self, index) -> nn.Module: ...    # C->Y module of a member
    def member_classify(self, concepts, index) -> Tensor: ...   # provided
    def alpha_grad_parameters(self) -> Iterator[nn.Parameter]: ...
    def export_members(self, out_dir) -> None: ...           # optional, default no-op
```

Rules an implementation must respect:

- `forward` returns **logits**; callers apply `sigmoid` / `softmax` themselves.
  The C → Y classifier consumes concept *logits*.
- `member_concepts(x, i)` must equal `forward(x)[1][i]`, and
  `member_classify(member_concepts(x, i), i)` must equal `forward(x)[0][i]`.
  The SHAP task relies on this; `tests/test_models.py` checks it.
- `_register_alpha()` is called **last** in `__init__` so that `alpha` is the
  final parameter, as in existing checkpoints.
- The model must be left in a state where every trainable parameter has
  `requires_grad=True` after any method returns (relevant for LoRA, section 6).

### 4.2 Registries

| Dataclass | Table | Key fields |
|---|---|---|
| `ExperimentSpec` | `config.EXPERIMENTS` | `name`, `architecture` (`lora` / `full` / `shared_encoder`), `objective` (`diverse` / `independent`), `description` |
| `DatasetSpec` | `data.registry.DATASETS` | `name`, `n_attributes`, `n_classes`, `default_dir`, `setup`, `color_jitter` |
| `BackboneSpec` | `models.backbones` (`register_backbone`) | `name`, `load`, `feature_dim`, `lora_targets`, `use_pooler` |

`LossConfig` (in `training.losses`) carries the objective's hyper-parameters
and validates them; `loss_config_from_args` builds it from run options.

### 4.3 Split files

`train.pkl`, `val.pkl`, `test.pkl`: each a pickled list of
`{"image_path": str, "class_label": int, "attribute_label": sequence}`.
Relative `image_path` values are resolved against the dataset folder. The key
`img_path` is accepted as a synonym for files written by older code. A batch
from the loaders is a dict with `img` `[B,3,H,W]`, `class_label` `[B]` (long)
and `attribute_label` `[B, n_attributes]` (float).

### 4.4 Run directory

File names are constants in `training/trainer.py` (`CONFIG_FILE`,
`BEST_MODEL_FILE`, `SUMMARY_FILE`). `config.json` is `vars(args)` plus the
resolved `data_dir`, `n_attributes`, `n_classes` and `package_version`. When
you add a command-line option that changes how the model is *built*, also:

- pass it through `build_model_from_args`,
- give it a default in `_LEGACY_DEFAULTS` in `evaluation/runner.py`, so that
  run directories written before the option existed still load,
- add it to `_RUN_OPTIONS` in `cli/evaluate.py` if users should be able to
  override it.

`checkpoint_misc.pt` holds `epoch`, `best_val_loss`, `best_val_acc`,
`best_epoch`.

### 4.5 Checkpoint format

`best_model.pth` is the ensemble's `state_dict`. Its key names are a
**compatibility contract**: checkpoints produced by the research code load
unchanged, and `tests/test_models.py::test_state_dict_keys_are_stable` fails
if a key changes. Renaming an attribute in `models/` renames keys.

| Architecture | Keys |
|---|---|
| `lora` | `shared_backbone.*` (frozen backbone with `lora_A.lora_<i>` / `lora_B.lora_<i>` tensors inside the adapted layers), `lora_models.model.*` (the same tensors seen through the PEFT wrapper), `final_heads.<i>.concept_head.<a>.linear.{weight,bias}`, `final_heads.<i>.classifier.linear.{weight,bias}`, `alpha` |
| `full` | `branches.<i>.model_x_to_c.model.*`, `branches.<i>.model_x_to_c.all_fc.<a>.fc.{weight,bias}`, `branches.<i>.model_c_to_y.linear.{weight,bias}`, `alpha` |
| `shared_encoder` | `model_x_to_c.model.*`, `model_x_to_c.all_fc.<a>.fc.*`, `branches_c_to_y.<i>.model_c_to_y.linear.*`, `alpha` |

The backbone appears under two prefixes in a `lora` checkpoint because the
module is registered both directly and inside the PEFT wrapper; the tensors
are shared in memory but stored twice on disk. This is inherited from the
research code and kept so that its checkpoints load.

`load_weights` is strict except that `alpha` may be missing, and it converts
the legacy *list of per-member state dicts* that the research code wrote for
the `random` baseline (`convert_legacy_state`).

---

## 5. Extending the package

### 5.1 Add a dataset

1. Create `cbm_ensemble/data/<name>.py` with

   ```python
   def setup(data_dir: str) -> str:
       """Create train/val/test.pkl if missing; return the folder that holds them."""
       data_dir = os.path.abspath(data_dir)
       if splits_exist(data_dir):
           return data_dir
       samples = [...]   # {"image_path", "class_label", "attribute_label"} per image
       write_splits(data_dir, split_50_25_25(samples))
       return data_dir
   ```

   Make it idempotent (return early when the files exist), deterministic, and
   give a `FileNotFoundError` that names the expected layout when raw files are
   missing.
2. Add `DatasetSpec("<name>", n_attributes, n_classes, "<default folder>", <module>.setup)`
   to `DATASETS` in [data/registry.py](../cbm_ensemble/data/registry.py).
   `--dataname` choices update automatically.
3. Add a test in `tests/test_data.py` that builds a miniature copy of the raw
   layout in `tmp_path` and runs `setup` (see `test_cub_setup`).
4. Document the dataset in [datasets.md](datasets.md) and the README table.

### 5.2 Add a backbone

Register a `BackboneSpec`, either in
[models/backbones.py](../cbm_ensemble/models/backbones.py) (built in) or in
your own code before calling `train`:

```python
from transformers import AutoModel
from cbm_ensemble.models import BackboneSpec, register_backbone

register_backbone(BackboneSpec(
    name="facebook/dinov2-base",
    load=lambda: AutoModel.from_pretrained("facebook/dinov2-base"),
    feature_dim=lambda m: m.config.hidden_size,
    lora_targets=("query", "value"),
))
```

Requirements:

- Calling the loaded module on an image batch returns an object with
  `last_hidden_state` (the feature is token 0), or `pooler_output` when
  `use_pooler=True`.
- For the LoRA architecture the module must be a `transformers`
  `PreTrainedModel` (the ensemble uses its `add_adapter` / `save_pretrained`
  PEFT integration), and `lora_targets` must name `nn.Linear` / `nn.Conv2d`
  sub-modules by name suffix. Check which modules match with
  `[n for n, _ in model.named_modules() if n.endswith(targets)]`: a target
  that matches nothing is silently ignored when others match.

`tests/conftest.py` registers two tiny backbones this way and is a working
example.

### 5.3 Add an architecture

1. Subclass `ConceptEnsemble` in `cbm_ensemble/models/`, following the rules in
   section 4.1. Set `shares_concepts` / `diversity_space` if the defaults do
   not apply.
2. Add a branch for it in `build_model` and its name to `ARCHITECTURES`
   ([models/factory.py](../cbm_ensemble/models/factory.py)).
3. Add an `ExperimentSpec` that uses it (section 5.4).
4. Add its name to the parametrised tests in `tests/test_models.py`
   (`test_forward_shapes`, `test_member_accessors_agree_with_forward`), add its
   expected keys to `test_state_dict_keys_are_stable`, and add the experiment
   to the `trained_runs` fixture in `tests/conftest.py`.

No change to training or evaluation code should be necessary. If one is, the
interface is missing something: extend `ConceptEnsemble` rather than adding
`isinstance` checks elsewhere.

### 5.4 Add an experiment type or an objective

An experiment that recombines existing parts is one line in `EXPERIMENTS`:

```python
ExperimentSpec("X2C_frozen", "full", "independent", "..."),
```

A new objective needs: its name in `OBJECTIVES`, a branch in `compute_losses`
that produces `total` and `member_total`, any new hyper-parameters as fields of
`LossConfig` (and options in `cli/train.py` wired through
`loss_config_from_args`), and tests in `tests/test_losses.py` that check the
value against a hand computation, as the existing ones do.

### 5.5 Add an evaluation task

1. Write `evaluate_<task>(model, loader, device, output_dir, ...) -> dict` in a
   new module under `cbm_ensemble/evaluation/`. Use only the `ConceptEnsemble`
   interface. Write result files into `output_dir` and return the key numbers.
2. Add the task name to `TASKS` and a dispatch branch in `evaluate_run`
   ([evaluation/runner.py](../cbm_ensemble/evaluation/runner.py)), and add the
   name to `TASK_CHOICES` in `cli/evaluate.py` so `--task` accepts it.
3. Add a test using the `trained_runs` fixture, and document the outputs in the
   user guide.

---

## 6. How the LoRA ensemble works

[models/lora.py](../cbm_ensemble/models/lora.py) is short but depends on the
behaviour of `peft` and `transformers` in ways that are easy to break.

**Construction.** `peft.LoraModel(backbone, config, "lora_0")` injects adapter
layers into the backbone *in place* and freezes all original weights. Each
adapted layer then holds `lora_A` / `lora_B` dictionaries keyed by adapter
name. The remaining adapters (`lora_1` ...) are added with the backbone's own
`add_adapter(adapter_config=..., adapter_name=...)`, the PEFT integration of
`transformers.PreTrainedModel`; the call reaches the backbone because
`LoraModel` forwards unknown attributes to the wrapped model. This is what
makes `save_pretrained` write an adapter-only folder later.
(`_hf_peft_config_loaded` is set explicitly for the one-member case, where
`add_adapter` is never called.)

**Forward.** Members run one after another:
`set_adapter("lora_<i>")` → backbone forward → member `i`'s heads. The backbone
weights are shared; only the active adapter contributes.

**The `requires_grad` trap.** `set_adapter(name)` not only selects the active
adapter, it also sets `requires_grad=False` on every other adapter. After the
loop only the last member's adapter would be trainable. `_activate_all()`
therefore re-activates all adapters and restores `requires_grad=True` on a
cached list of LoRA parameters; it is called at the end of every method that
switches adapters. Autograd is unaffected by the temporary flag changes,
because each member's graph is recorded while its own adapter is trainable.
`test_lora_training_step_updates_every_adapter_but_not_the_backbone` guards
this.

**Gradient checkpointing.** With `--gradient_checkpointing` each member's
forward runs under `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`
and is recomputed during `backward()`. Two consequences:

- The recomputation calls `_member_forward` again, which switches adapters
  again, so `_activate_all()` must also run at the end of the *recomputation*.
- By default, non-reentrant checkpointing stops the recomputation as soon as
  the needed activations exist, which skips that trailing `_activate_all()`
  and leaves one adapter trainable when the optimizer steps. The call is
  therefore wrapped in `set_checkpoint_early_stop(False)`.
  `test_gradient_checkpointing_gives_identical_results` fails without it.

**Modes.** `train()` is overridden to keep the backbone in `eval()` mode.

**Export.** `export_members` activates one adapter at a time and calls
`save_pretrained`, which writes the active adapter only, then saves the
member's heads next to it.

**Cost.** For ViT-S/16 the targets `qkv` and `proj` match the attention
projections of all 12 blocks and the patch-embedding convolution; at rank 8
that is 230,400 trainable weights per member. Heads add
`n_attributes · (feature_dim + 1) + n_attributes · n_classes + n_classes`.

---

## 7. Testing

```bash
pip install -e ".[dev]"
pytest                      # whole suite, CPU only, under a minute
pytest tests/test_losses.py -k alpha
```

The suite needs no network, GPU or dataset. `tests/conftest.py` registers two
tiny randomly initialised ViT backbones (`test/tiny-vit`,
`test/tiny-vit-pooler`) and creates the toy dataset; the `trained_runs`
fixture trains every experiment type for two epochs once per session, and the
evaluation tests reuse those runs.

| File | What it protects |
|---|---|
| `test_losses.py` | Each objective against hand-computed values; stop-gradient in the diversity term; the α mapping and update. |
| `test_models.py` | Output shapes; member accessors vs. `forward`; adapter isolation; which parameters train; backbone stays in eval mode; gradient checkpointing gives identical losses and gradients; checkpoint key names; legacy checkpoint conversion; export. |
| `test_data.py` | Split format, loaders, transforms, registry, data-root resolution, and the CUB / AwA2 / Derm7pt `setup` functions on miniature raw layouts. |
| `test_training.py` | `run_epoch` metrics, that evaluation changes nothing, loss decreases, run-directory contents, resume, early stopping, model selection. |
| `test_evaluation.py` | CKA and similarity properties, SHAP helpers, config precedence, all three tasks, and that evaluation reproduces the trainer's numbers. |
| `test_cli.py` | Parser defaults, experiment presets, train → evaluate through the command line. |

What the suite does **not** cover, and how to check it by hand after touching
the relevant code:

- *Real pretrained backbones.* Run the README quickstart on a GPU; it uses the
  real ViT-S/16. For another backbone add `--vit_model_name <name>`.
- *Dataset downloads* (AwA2, CIFAR-10 with CLIP, CelebA). Run the dataset's
  `setup` once on a machine with network access.
- *Numerical agreement with existing checkpoints.* Evaluate a known run with
  `cbm-eval --task accuracy` and compare with its recorded numbers.

On a SLURM cluster run the tests on a compute node, for example
`srun -p general -n 1 -c 4 --mem=16G -t 30:00 python -m pytest -q`.

The GitHub Actions workflow in `.github/workflows/tests.yml` installs the CPU
build of PyTorch and runs the suite on every push and pull request.

---

## 8. Known quirks

These are deliberate, and each is kept for a reason. Read this before
"fixing" one.

1. **`alpha` is an `nn.Parameter` that the optimizer also sees.** Its value is
   overwritten from gradient statistics every training step, so the
   optimizer's own update to it has no lasting effect. It stays a parameter
   because it is part of the checkpoint format and of the optimizer state of
   existing runs.
2. **LoRA dropout is inactive.** The backbone, and with it the adapter layers,
   stays in `eval()` mode during training, so `--lora_dropout` only ends up in
   the saved adapter configuration. Enabling it would change training
   behaviour relative to all existing results. If you want it, make it an
   explicit, off-by-default option and record it in `config.json`.
3. **`"out"` in the ViT-B LoRA targets matches no module.** Adapters are
   attached to `query`, `key` and `value` only. The entry is kept so adapter
   configurations stay identical to existing checkpoints.
4. **Swin-T's feature size is hard-coded to 768**, the width of its pooled
   output.
5. **The worst-member `max` gives zero, not missing, gradients** to the other
   members (section 3). With Adam, a parameter with zero gradient still moves
   while its momentum decays. The research code behaved this way for `Lora`
   but used Python's `max` for `X2C`, where non-worst members' C → Y heads got
   no gradient at all. The package uses the first behaviour everywhere.
6. **The backbone is stored twice in LoRA checkpoints** (section 4.5).
7. **`--save_traj` saves epochs 1, 11, 21, ...** (`epoch % 10 == 1`).
8. **Version pins.** `transformers>=4.56,<4.57` and `peft>=0.17,<0.18` in
   `pyproject.toml` are narrow on purpose: section 6 relies on internals
   (`add_adapter` on the base model, `_hf_peft_config_loaded`, the side effects
   of `set_adapter`). See section 10 for how to move them.
9. **Kernel SHAP uses NumPy's global random state**; `evaluate_concept_importance`
   seeds it, which also affects other NumPy randomness in the process.

---

## 9. Relation to the research code

The package is a consolidation of the core of the `NN-rset` research
repository. If you need to trace a behaviour back, or load old results, this
is where things went:

| Research code | This package |
|---|---|
| `train.py`: `run_epoch_lora_par`, `run_epoch_lora_random`, `run_epoch_ensemble_e2e`, `run_ensembleC2Y`, `run_epoch_independent`, sparse and weight-L1 variants | `training/engine.py::run_epoch` + `training/losses.py::compute_losses` |
| `train.py`: `train`, `parse_arguments` | `training/trainer.py::train`, `cli/train.py` |
| `models.py`: `LoraEnsemble`, `LoraEnsemble_gc` | `models/lora.py::LoraEnsemble` (`gradient_checkpointing` flag) |
| `models.py`: `SingleE2EBranch`, `EnsembleXtoCtoY`, `EnsembleXtoCtoY_gc` | `models/full.py::CBMBranch`, `FullEnsemble` |
| `models.py`: `EnsembleWithSharedXtoC` | `models/full.py::SharedEncoderEnsemble` |
| `template_model.py`: ViT wrappers, `MLP`, `FC` | `models/backbones.py`, `models/layers.py` |
| `evaluation.py`: tasks `task_acc`, `similarity`, `SHAP` | `evaluation/accuracy.py`, `similarity.py`, `importance.py` |
| `analysis.py` | `utils.py` |
| `datasets/*_dataset.py` | `data/*.py` |
| `config.py`: `BASE_DIR`, dataset size tables | `--data_root` / `CBM_DATA_ROOT`; `data/registry.py` |
| `run.sh`, `evaluate_one.sh` | `scripts/train.sbatch`, `scripts/evaluate.sbatch` |
| Experiment types `Sparse_Concept`, `Weight_l1` | `--lambda_concept_l1`, `--lambda_weight_l1` on any experiment |

Not carried over: CNN backbones (Inception, ResNet, VGG), the partial- and
convolutional-sharing variants, shared LoRA adapters (`-share_mask`), the
HAM10000 loader, profiling switches and the analysis/plot scripts.
Behavioural differences are listed in [CHANGELOG.md](../CHANGELOG.md).

Old run directories have no `config.json`; evaluate them by passing the model
options to `cbm-eval` (see the user guide, "Common tasks").

---

## 10. Maintenance checklist

**For every change**

- Run `pytest`.
- If command-line options, output files or defaults changed, update
  [user_guide.md](user_guide.md) and the README.
- If behaviour changed, add a line to [CHANGELOG.md](../CHANGELOG.md) and bump
  `__version__` in `cbm_ensemble/__init__.py` and `version` in
  `pyproject.toml` (they must agree; the version is written into every
  `config.json`).
- Never rename attributes in `models/` without a migration in
  `convert_legacy_state`.

**Upgrading `transformers` / `peft`**

1. Widen the pins in `pyproject.toml` and install the new versions.
2. Run `pytest tests/test_models.py`. The tests that matter most:
   `test_lora_members_use_their_own_adapter`,
   `test_lora_training_step_updates_every_adapter_but_not_the_backbone`,
   `test_gradient_checkpointing_gives_identical_results`,
   `test_lora_export_members`, `test_state_dict_keys_are_stable`.
3. Run the README quickstart on a GPU with the real backbone and confirm that
   `Trainable parameters` in `log.txt` is unchanged and that a `lora_0/`
   folder with `adapter_model.safetensors` appears.
4. Evaluate one existing checkpoint with `cbm-eval --task accuracy` and
   compare with its previous `accuracy_ensemble.csv`.
5. Update `requirements.txt` with the versions you tested.
