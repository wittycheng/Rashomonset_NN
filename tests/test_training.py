"""The epoch loop and the trainer, end to end on the toy dataset."""

import json
import math
import os

import pytest
import torch

from cbm_ensemble.data import build_dataloaders, get_dataset_spec
from cbm_ensemble.models import build_model
from cbm_ensemble.training import LossConfig, run_epoch, split_into_folds, train

from .conftest import IMAGE_SIZE, N_ATTRIBUTES, N_CLASSES, TINY

DEVICE = torch.device("cpu")


@pytest.fixture(scope="module")
def loaders(toy_dir):
    spec = get_dataset_spec("custom", N_ATTRIBUTES, N_CLASSES)
    return build_dataloaders(spec, toy_dir, 16, num_workers=0, resolution=IMAGE_SIZE)


def _model(architecture="lora", n=3):
    return build_model(architecture, n, N_CLASSES, N_ATTRIBUTES, backbone_name=TINY)


def _optimizer(model, lr=0.01):
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)


@pytest.mark.parametrize("architecture,objective", [
    ("lora", "diverse"), ("lora", "independent"), ("full", "diverse"),
    ("full", "independent"), ("shared_encoder", "diverse"),
])
def test_run_epoch_metrics(loaders, architecture, objective):
    model = _model(architecture)
    metrics = run_epoch(model, loaders[0], LossConfig(objective), DEVICE, _optimizer(model))
    assert metrics.num_samples == 48
    assert math.isfinite(metrics.loss)
    assert 0.0 <= metrics.ensemble_acc <= 100.0
    for values in (metrics.member_loss, metrics.class_loss, metrics.concept_loss,
                   metrics.diversity, metrics.class_acc, metrics.concept_acc):
        assert len(values) == 3 and all(math.isfinite(v) for v in values)


def test_evaluation_pass_changes_nothing(loaders):
    model = _model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    first = run_epoch(model, loaders[1], LossConfig("diverse"), DEVICE)
    second = run_epoch(model, loaders[1], LossConfig("diverse"), DEVICE)
    assert first.loss == pytest.approx(second.loss)
    assert not model.training
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_alpha_is_adapted_only_by_the_diverse_objective(loaders):
    config = LossConfig("diverse", alpha_min=0.2, alpha_max=0.4)
    model = _model()
    run_epoch(model, loaders[0], config, DEVICE, _optimizer(model))
    assert 0.19 <= model.alpha.item() <= 0.41

    model = _model()
    run_epoch(model, loaders[0], LossConfig("independent"), DEVICE, _optimizer(model))
    assert model.alpha.item() == pytest.approx(1.0)


def test_training_reduces_the_loss(loaders):
    model = _model("lora")
    optimizer = _optimizer(model, lr=0.02)
    config = LossConfig("independent")
    history = [run_epoch(model, loaders[0], config, DEVICE, optimizer).loss for _ in range(6)]
    assert history[-1] < history[0]


def test_regularisers_are_reported_per_member(loaders):
    model = _model()
    config = LossConfig("diverse", lambda_concept_l1=0.1, lambda_weight_l1=0.01)
    metrics = run_epoch(model, loaders[1], config, DEVICE)
    assert set(metrics.extras) == {"concept_l1", "weight_l1"}
    assert len(metrics.extras["weight_l1"]) == 3


def test_split_into_folds(loaders):
    folds = split_into_folds(loaders[2], 3)
    indices = [sorted(fold.dataset.indices) for fold in folds]
    assert [len(i) for i in indices] == [16, 16, 16]
    assert sorted(sum(indices, [])) == list(range(48))  # disjoint and complete
    again = [sorted(fold.dataset.indices) for fold in split_into_folds(loaders[2], 3)]
    assert indices == again  # deterministic


# ---------------------------------------------------------------------- trainer
@pytest.mark.parametrize("exp", ["Lora", "Lora_random", "X2C", "random", "C2Y"])
def test_train_writes_run_directory(trained_runs, exp):
    log_dir = trained_runs[exp]
    files = set(os.listdir(log_dir))
    assert {"config.json", "log.txt", "best_model.pth", "summary.json", "checkpoint_model.pth",
            "checkpoint_optimizer.pt", "checkpoint_scheduler.pt", "checkpoint_misc.pt"} <= files

    with open(os.path.join(log_dir, "config.json")) as handle:
        config = json.load(handle)
    assert config["exp"] == exp and config["n_attributes"] == N_ATTRIBUTES and config["n_classes"] == N_CLASSES

    with open(os.path.join(log_dir, "summary.json")) as handle:
        summary = json.load(handle)
    assert 1 <= summary["best_epoch"] <= 2
    assert set(summary["final_epoch"]) == {"train", "val", "test"}

    log = open(os.path.join(log_dir, "log.txt")).read()
    assert "Epoch [2/2]" in log and "[Child 2] Test" in log and "Total Training Time" in log

    has_adapters = {"lora_0", "lora_1", "lora_2"} <= files
    assert has_adapters == exp.startswith("Lora")


def test_resume_continues_from_the_last_epoch(tmp_path, make_args):
    train(make_args("Lora", tmp_path, epochs=1))
    assert torch.load(tmp_path / "checkpoint_misc.pt")["epoch"] == 1

    summary = train(make_args("Lora", tmp_path, epochs=3, resume=True))
    state = torch.load(tmp_path / "checkpoint_misc.pt")
    assert state["epoch"] == 3 and state["best_epoch"] == summary["best_epoch"]
    log = (tmp_path / "log.txt").read_text()
    assert "Resumed from epoch 1." in log
    assert log.count("Epoch [1/") == 1 and "Epoch [2/3]" in log and "Epoch [3/3]" in log


def test_resume_without_checkpoint_starts_from_scratch(tmp_path, make_args):
    train(make_args("Lora_random", tmp_path, epochs=1, resume=True))
    assert "No checkpoint found" in (tmp_path / "log.txt").read_text()


def test_early_stopping(tmp_path, make_args):
    # With a zero learning rate the validation loss never improves after epoch 1.
    summary = train(make_args("Lora_random", tmp_path, epochs=6, lr=0.0, patience=2))
    assert summary["best_epoch"] == 1
    log = (tmp_path / "log.txt").read_text()
    assert "Early stopping" in log and "Epoch [3/6]" in log and "Epoch [4/6]" not in log


def test_model_selection_by_accuracy(tmp_path, make_args):
    summary = train(make_args("Lora", tmp_path, acc_earlystop=True))
    assert 1 <= summary["best_epoch"] <= 2
    assert summary["best_val_ensemble_acc"] >= 0.0


def test_save_traj_keeps_intermediate_weights(tmp_path, make_args):
    train(make_args("Lora_random", tmp_path, epochs=1, save_traj=True))
    assert (tmp_path / "epoch1_model.pth").is_file()
