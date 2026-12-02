# Changelog

All notable changes to this package are recorded here. Versions follow
[Semantic Versioning](https://semver.org/).

## 1.0.0

First release as an installable package. It consolidates the core of the
`NN-rset` research code (training, models, evaluation, dataset preparation)
into the `cbm_ensemble` package with command-line tools, tests and
documentation.

### Compatibility with the research code

- Checkpoints written by the research code load unchanged (same `state_dict`
  key names), including the list-style checkpoints of the `random` baseline.
- With equal seeds and inputs, the LoRA ensemble produces the same outputs as
  the research code for the same weights, and training steps of `Lora`,
  `Lora_random` and `random` update the weights identically.
- Reference check: a ten-member `Lora` ensemble trained on AwA2 with the
  research code was re-evaluated with `cbm-eval`. Ensemble accuracy on train,
  validation and test (99.129 / 96.906 / 96.812 %) and its test standard
  deviation are identical to the recorded values; per-member class and concept
  accuracies differ by less than 1e-6 percentage points; all five similarity
  measures agree with the recorded four-decimal values.

### Changed behaviour

Read these before comparing new results with numbers produced by the research
code.

- **SHAP concept importance for LoRA ensembles now uses each member's own
  adapter.** In the research code the check that selected the LoRA code path
  never matched, so every member's concept activations were computed with all
  adapters active at once. Importance values and their cosine similarities for
  `Lora` / `Lora_random` runs will therefore differ from previously recorded
  ones. Other architectures are unaffected.
- **`--acc_earlystop` selects on validation ensemble accuracy.** Previously it
  used the validation accuracy of the last member only.
- **`--resume` restores the epoch counter and best-model bookkeeping.**
  Previously a resumed run restarted at epoch 1 and forgot its best
  validation loss.
- **`X2C`: non-worst members receive zero gradients instead of none** for the
  worst-member class-loss term, as `Lora` always did. With Adam this changes
  later training steps slightly (the first step is identical).
- **Cosine similarities are averaged over all test samples** instead of over
  batches, which gave the last, smaller batch too much weight. The values no
  longer depend on the batch size; the difference is far below the four
  decimals that are reported (see the reference check above).
- **Weight decay is applied uniformly** to all trained parameters, default 0.
- **`random` is trained with a single optimizer over all members.** This is
  mathematically the same as one optimizer per member. Its logged total loss
  is now the sum over members rather than the mean.
- **`--expand_dim > 0` works.** The hidden-layer variant of the C → Y
  classifier raised an error before.
- **AwA2 preparation does not download again** when the extracted data is
  already present.

### Interface changes

- Entry points `cbm-train` and `cbm-eval` replace `python train.py` and
  `python evaluation.py`. All options use two dashes (`--exp`, `--log_dir`,
  `--dataname`, ...).
- The dataset location is given with `--data_root` or `CBM_DATA_ROOT` instead
  of editing `BASE_DIR` in `config.py`.
- `cbm-train` writes `config.json` and `summary.json`; `cbm-eval` reads the
  model description from `config.json`.
- Experiment types `Sparse_Concept` and `Weight_l1` became the options
  `--lambda_concept_l1` and `--lambda_weight_l1`, usable with any experiment.
- Evaluation task names: `accuracy` (was `task_acc`), `similarity`, `shap`
  (was `SHAP`). Result file names are unchanged; `similarity_summary.json` and
  `concept_importance.csv` are new.
- Custom datasets are supported through `--dataname custom`.

### Removed

- CNN encoders (InceptionV3, ResNet, VGG-16).
- Experiment types `PartialX2C`, `ConvParX2C`, `SConvParX2C`, `Revolver` and
  `Dropout`.
- Shared and partially shared LoRA adapters (`-share_mask`).
- The HAM10000 dataset loader.
- The `covariance` evaluation task, profiling switches, and the
  analysis / plotting scripts.
