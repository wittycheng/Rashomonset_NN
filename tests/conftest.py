"""Shared fixtures.

The tests never download pretrained weights: they register two tiny, randomly
initialised ViT backbones and train on the synthetic toy dataset, so the whole
suite runs on a CPU in about a minute.
"""

import pytest
import torch
from transformers import ViTConfig, ViTModel

from cbm_ensemble.cli.train import build_parser
from cbm_ensemble.data import make_toy_dataset
from cbm_ensemble.models import BackboneSpec, register_backbone
from cbm_ensemble.training import train

TINY = "test/tiny-vit"
TINY_POOLER = "test/tiny-vit-pooler"
IMAGE_SIZE = 32
N_ATTRIBUTES = 6
N_CLASSES = 4


def _tiny_vit(pooler: bool):
    def load():
        config = ViTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                           intermediate_size=64, image_size=IMAGE_SIZE, patch_size=8)
        return ViTModel(config, add_pooling_layer=pooler)

    return load


for _name, _pooler in ((TINY, False), (TINY_POOLER, True)):
    register_backbone(
        BackboneSpec(name=_name, load=_tiny_vit(_pooler), feature_dim=lambda m: m.config.hidden_size,
                     lora_targets=("query", "value"), use_pooler=_pooler),
        overwrite=True,
    )


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def toy_dir(tmp_path_factory):
    """A toy dataset with 48 images per split."""
    path = tmp_path_factory.mktemp("toy")
    return make_toy_dataset(str(path), n_attributes=N_ATTRIBUTES, n_classes=N_CLASSES,
                            samples_per_split=48, image_size=IMAGE_SIZE, seed=0)


@pytest.fixture(scope="session")
def make_args(toy_dir):
    """Factory for training arguments on the toy dataset with the tiny backbone."""

    def factory(exp, log_dir, **overrides):
        argv = [
            "--exp", exp, "--log_dir", str(log_dir),
            "--dataname", "custom", "--data_dir", toy_dir,
            "--n_attributes", str(N_ATTRIBUTES), "--n_classes", str(N_CLASSES),
            "--vit_model_name", TINY, "--resolution", str(IMAGE_SIZE),
            "--num_models", "3", "--batch_size", "16", "--epochs", "2",
            "--num_workers", "0", "--device", "cpu", "--lr", "0.01",
        ]
        args = build_parser().parse_args(argv)
        for key, value in overrides.items():
            assert hasattr(args, key), f"unknown option {key}"
            setattr(args, key, value)
        return args

    return factory


@pytest.fixture(scope="session")
def trained_runs(tmp_path_factory, make_args):
    """One short training run per experiment type; maps experiment name -> run directory."""
    runs = {}
    for exp in ("Lora", "Lora_random", "X2C", "random", "C2Y"):
        log_dir = tmp_path_factory.mktemp(f"run_{exp}")
        train(make_args(exp, log_dir))
        runs[exp] = str(log_dir)
    return runs
