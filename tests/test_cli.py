"""Command-line interfaces."""

import os

import pytest

from cbm_ensemble.cli import evaluate as evaluate_cli
from cbm_ensemble.cli import train as train_cli
from cbm_ensemble.config import EXPERIMENTS, get_experiment

from .conftest import IMAGE_SIZE, N_ATTRIBUTES, N_CLASSES, TINY


@pytest.mark.parametrize("module", [train_cli, evaluate_cli])
def test_help(module, capsys):
    with pytest.raises(SystemExit) as exit_info:
        module.main(["--help"])
    assert exit_info.value.code == 0
    assert "--log_dir" in capsys.readouterr().out


def test_train_parser_defaults():
    args = train_cli.build_parser().parse_args(
        ["--exp", "Lora", "--log_dir", "x", "--dataname", "CUB"])
    assert (args.num_models, args.lr, args.batch_size, args.epochs) == (10, 1e-4, 64, 500)
    assert (args.lora_r, args.lora_alpha, args.alpha_min, args.alpha_max) == (8, 16, 0.5, 1.0)
    assert args.lambda_c_acc == 1.0 and args.weight_decay == 0.0 and args.patience == 30
    assert not (args.use_dora or args.resume or args.wandb or args.gradient_checkpointing)


def test_train_parser_rejects_unknown_experiment():
    with pytest.raises(SystemExit):
        train_cli.build_parser().parse_args(["--exp", "Nope", "--log_dir", "x", "--dataname", "CUB"])


def test_experiment_presets():
    assert set(EXPERIMENTS) == {"Lora", "Lora_random", "X2C", "random", "C2Y"}
    assert (get_experiment("Lora").architecture, get_experiment("Lora").objective) == ("lora", "diverse")
    assert (get_experiment("random").architecture, get_experiment("random").objective) == ("full", "independent")
    with pytest.raises(KeyError):
        get_experiment("Nope")


def test_train_then_evaluate_from_the_command_line(tmp_path, toy_dir):
    log_dir = str(tmp_path / "run")
    train_cli.main([
        "--exp", "Lora", "--log_dir", log_dir, "--dataname", "custom", "--data_dir", toy_dir,
        "--n_attributes", str(N_ATTRIBUTES), "--n_classes", str(N_CLASSES),
        "--vit_model_name", TINY, "--resolution", str(IMAGE_SIZE), "--num_models", "2",
        "--batch_size", "16", "--epochs", "1", "--num_workers", "0", "--device", "cpu",
        "--use_dora", "--lambda_weight_l1", "0.001",
    ])
    assert os.path.isfile(os.path.join(log_dir, "best_model.pth"))

    # No model options needed: they are read from config.json (including --use_dora).
    evaluate_cli.main([
        "--log_dir", log_dir, "--task", "all", "--batch_size", "16", "--num_workers", "0",
        "--resolution", str(IMAGE_SIZE), "--device", "cpu",
        "--shap_samples", "8", "--shap_nsamples", "30",
    ])
    for name in ("accuracy_ensemble.csv", "similarity_summary.json", "concept_importance.csv"):
        assert os.path.isfile(os.path.join(log_dir, name)), name
