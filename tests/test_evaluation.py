"""Evaluation: similarity measures, SHAP helpers and the three tasks on trained toy runs."""

import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from cbm_ensemble.evaluation import (
    cka,
    cosine_matrix,
    evaluate_run,
    gram_linear,
    gram_rbf,
    prediction_similarity,
    resolve_run_config,
    top_k_union,
)

from .conftest import IMAGE_SIZE, N_ATTRIBUTES

EVAL = dict(batch_size=16, num_workers=0, resolution=IMAGE_SIZE, device="cpu")


# ------------------------------------------------------------------ measures
def test_cka_of_a_representation_with_itself_is_one():
    x = torch.randn(30, 5)
    assert cka(x, x, gram_linear) == pytest.approx(1.0, abs=1e-4)
    assert cka(x, x, gram_rbf) == pytest.approx(1.0, abs=1e-4)


def test_linear_cka_is_invariant_to_rotation_and_scale():
    x, y = torch.randn(40, 6), torch.randn(40, 6)
    rotation, _ = torch.linalg.qr(torch.randn(6, 6))
    assert cka(x, y, gram_linear) == pytest.approx(cka(x @ rotation * 3.0, y, gram_linear), abs=1e-4)
    assert 0.0 <= cka(x, y, gram_linear) < 1.0


def test_prediction_similarity_for_identical_and_different_members():
    y, c = torch.randn(20, 4), torch.randn(20, 6)
    same = prediction_similarity([y, y.clone()], [c, c.clone()])
    assert same["class_cosine"][0, 1] == pytest.approx(1.0, abs=1e-5)
    assert same["class_hamming"][0, 1] == 0.0
    assert same["concept_cosine"][0, 1] == pytest.approx(1.0, abs=1e-5)
    assert same["concept_cka_linear"][0, 1] == pytest.approx(1.0, abs=1e-4)

    other = prediction_similarity([y, -y], [c, -c], include_concepts=False)
    assert set(other) == {"class_cosine", "class_hamming"}
    assert other["class_cosine"][0, 1] == pytest.approx(-1.0, abs=1e-5)
    assert other["class_hamming"][0, 1] == 1.0  # argmax always differs
    assert np.allclose(other["class_hamming"], other["class_hamming"].T)


def test_importance_helpers():
    vectors = [np.array([5.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 5.0])]
    matrix = cosine_matrix(vectors)
    assert matrix[0, 0] == pytest.approx(1.0) and matrix[0, 1] == pytest.approx(0.0)
    assert top_k_union(vectors, k=1) == [0, 3]
    assert top_k_union(vectors, k=2) == [0, 1, 2, 3]


# ---------------------------------------------------------------- run config
def test_resolve_run_config_precedence(trained_runs):
    saved = resolve_run_config(trained_runs["Lora"])
    assert saved.exp == "Lora" and saved.num_models == 3 and saved.n_attributes == N_ATTRIBUTES
    overridden = resolve_run_config(trained_runs["Lora"], {"num_models": 5, "exp": None})
    assert overridden.num_models == 5 and overridden.exp == "Lora"  # None means "not given"


def test_resolve_run_config_needs_the_essentials(tmp_path):
    with pytest.raises(ValueError, match="--exp"):
        resolve_run_config(str(tmp_path))
    config = resolve_run_config(str(tmp_path), {"exp": "Lora", "dataname": "CUB", "num_models": 10})
    assert config.lora_r == 8 and config.use_dora is False  # legacy defaults


# --------------------------------------------------------------------- tasks
@pytest.mark.parametrize("exp", ["Lora", "random", "C2Y"])
def test_accuracy_task(trained_runs, tmp_path, exp):
    result = evaluate_run(trained_runs[exp], tasks=["accuracy"], output_dir=str(tmp_path), **EVAL)["accuracy"]
    assert 0.0 <= result["test"]["ensemble"] <= 100.0
    assert len(result["test"]["label"]) == len(result["test"]["label_std"]) == 3

    label = pd.read_csv(tmp_path / "accuracy_label.csv")
    assert list(label.columns) == ["model_id", "train", "eval", "test"] and len(label) == 3
    ensemble = pd.read_csv(tmp_path / "accuracy_ensemble.csv")
    assert list(ensemble["dataset"]) == ["train", "eval", "test"]
    assert ensemble["ensemble_accuracy"].iloc[2] == pytest.approx(result["test"]["ensemble"])
    for name in ("accuracy_concept.csv", "accuracy_label_std.csv", "accuracy_concept_std.csv",
                 "accuracy_ensemble_std.csv", "dataset_accuracy.txt"):
        assert (tmp_path / name).is_file()


def test_accuracy_matches_the_trainer(trained_runs, tmp_path):
    """Evaluating the final checkpoint reproduces the numbers the trainer logged."""
    log_dir = trained_runs["Lora_random"]
    with open(os.path.join(log_dir, "summary.json")) as handle:
        final = json.load(handle)["final_epoch"]
    result = evaluate_run(log_dir, tasks=["accuracy"], output_dir=str(tmp_path),
                          checkpoint=os.path.join(log_dir, "checkpoint_model.pth"), **EVAL)["accuracy"]
    assert result["eval"]["ensemble"] == pytest.approx(final["val"]["ensemble_acc"], abs=1e-4)
    assert result["eval"]["label"] == pytest.approx(final["val"]["member_class_acc"], abs=1e-4)
    assert result["test"]["ensemble"] == pytest.approx(final["test"]["ensemble_acc"], abs=1e-4)


def test_similarity_task(trained_runs, tmp_path):
    summary = evaluate_run(trained_runs["Lora"], tasks=["similarity"], output_dir=str(tmp_path), **EVAL)["similarity"]
    assert set(summary) == {"class_cosine", "class_hamming", "concept_cosine",
                            "concept_cka_linear", "concept_cka_rbf"}
    assert -1.0 <= summary["class_cosine"]["mean"] <= 1.0
    assert 0.0 <= summary["class_hamming"]["mean"] <= 1.0
    with open(tmp_path / "similarity_summary.json") as handle:
        assert json.load(handle).keys() == summary.keys()
    report = (tmp_path / "similarity_analysis_results.txt").read_text()
    assert "Centered Kernel Alignment" in report and "Model 2" in report


def test_similarity_task_skips_concepts_for_shared_encoder(trained_runs, tmp_path):
    summary = evaluate_run(trained_runs["C2Y"], tasks=["similarity"], output_dir=str(tmp_path), **EVAL)["similarity"]
    assert set(summary) == {"class_cosine", "class_hamming"}
    assert "skipped" in (tmp_path / "similarity_analysis_results.txt").read_text()


@pytest.mark.parametrize("exp", ["Lora", "X2C"])
def test_shap_task(trained_runs, tmp_path, exp):
    result = evaluate_run(trained_runs[exp], tasks=["shap"], output_dir=str(tmp_path),
                          shap_samples=12, shap_nsamples=40, **EVAL)["shap"]
    assert result["importance"].shape == (3, N_ATTRIBUTES)
    assert (result["importance"] >= 0).all() and result["importance"].sum() > 0
    assert -1.0 <= result["cosine"]["mean"] <= 1.0
    assert set(result["union"]) <= set(range(N_ATTRIBUTES))

    table = pd.read_csv(tmp_path / "concept_importance.csv")
    assert table.shape == (N_ATTRIBUTES, 4)
    for name in ("VI_cosine_similarity_children.txt", "VI_cosine_similarity_children_union_top10.txt",
                 "top_features_children.txt"):
        assert (tmp_path / name).is_file()
    assert "child_model_2" in (tmp_path / "top_features_children.txt").read_text()


def test_unknown_task_is_rejected(trained_runs):
    with pytest.raises(ValueError, match="Unknown task"):
        evaluate_run(trained_runs["Lora"], tasks=["nope"], **EVAL)
