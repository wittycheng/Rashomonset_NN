# Contributing

This file is the short version of how to work on the package. The
[developer guide](docs/developer_guide.md) has the background: architecture,
contracts, and step-by-step instructions for adding datasets, backbones,
architectures and evaluation tasks.

## Set up a development environment

```bash
git clone https://github.com/wittycheng/Rashomonset_NN.git
cd Rashomonset_NN
conda create -n cbm-ensemble python=3.11 -y
conda activate cbm-ensemble
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -e ".[dev]"
pytest
```

`conda env create -f environment.yml` does the same in one step for CUDA 11.8.
The editable install (`-e`) means code changes take effect without
reinstalling.

## Before you open a pull request

1. **Tests pass**: `pytest` (CPU only, under a minute). On a SLURM cluster run
   it on a compute node, e.g.
   `srun -p general -n 1 -c 4 --mem=16G -t 30:00 python -m pytest -q`.
2. **New behaviour has a test.** Tests use the tiny backbones and the toy
   dataset from `tests/conftest.py`; they must not need a GPU, the network or
   a real dataset.
3. **Documentation matches the code.** A new or changed command-line option,
   output file or default goes into [docs/user_guide.md](docs/user_guide.md)
   (and the README if it is one of the main options).
4. **The changelog has an entry** for anything a user could notice, and the
   version is bumped in both `cbm_ensemble/__init__.py` and `pyproject.toml`.
5. **Checkpoints still load.** Do not rename attributes of the model classes:
   attribute names are `state_dict` keys, and existing checkpoints depend on
   them. `tests/test_models.py::test_state_dict_keys_are_stable` will tell you.

## Conventions

- Training and evaluation code uses only the `ConceptEnsemble` interface. If
  you find yourself writing `isinstance(model, LoraEnsemble)` outside
  `models/`, extend the interface instead.
- New datasets, backbones and experiment types are added as registry entries,
  not as new branches in the trainer.
- Models return logits. Accuracies are percentages. Paths that a user supplies
  are never hard-coded.
- Public functions and classes have docstrings that say what they return and
  which files they write.
- Do not commit data, checkpoints or run directories; `.gitignore` already
  excludes the usual ones.

## Things that look wrong but are intentional

Several pieces of behaviour are kept for compatibility with existing results
(for example the inactive LoRA dropout and `alpha` being a parameter). They
are listed, with the reasons, under
[Known quirks](docs/developer_guide.md#8-known-quirks). Please read that list
before changing the LoRA ensemble or the objectives.

## Reporting a problem

Include the full command, the `config.json` of the run, the last lines of
`log.txt` or the traceback, and the output of
`pip list | grep -E "torch|transformers|peft|timm|shap"`.
