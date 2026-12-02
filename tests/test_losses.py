"""Loss terms and objectives, checked against hand computations."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cbm_ensemble.training import (
    LossConfig,
    alpha_from_avg_grad,
    compute_losses,
    diversity_losses,
    q_cosine,
    update_alpha,
)


class StubEnsemble:
    """Minimal object with the attributes compute_losses reads."""

    def __init__(self, n, n_attributes=5, n_classes=3, diversity_space="concepts", alpha=0.7):
        self.diversity_space = diversity_space
        self.alpha = nn.Parameter(torch.tensor(alpha))
        self.classifiers = [nn.Linear(n_attributes, n_classes) for _ in range(n)]

    def member_classifier(self, index):
        return self.classifiers[index]

    def alpha_grad_parameters(self):
        for classifier in self.classifiers:
            yield from classifier.parameters()


def _batch(n=3, batch=8, n_attributes=5, n_classes=3):
    y = [torch.randn(batch, n_classes, requires_grad=True) for _ in range(n)]
    c = [torch.randn(batch, n_attributes, requires_grad=True) for _ in range(n)]
    labels = torch.randint(0, n_classes, (batch,))
    concepts = torch.randint(0, 2, (batch, n_attributes)).float()
    return y, c, labels, concepts


def test_q_cosine_extremes():
    a = torch.randn(4, 6)
    assert q_cosine(a, a).item() == pytest.approx(1.0, abs=1e-6)
    assert q_cosine(a, -a).item() == pytest.approx(-1.0, abs=1e-6)
    assert q_cosine(a, 3.0 * a).item() == pytest.approx(1.0, abs=1e-6)  # scale invariant


def test_diversity_is_zero_when_members_agree():
    a = torch.randn(4, 6)
    for value in diversity_losses([a, a.clone(), a.clone()]):
        assert value.item() == pytest.approx(0.0, abs=1e-6)


def test_diversity_of_single_member_is_zero():
    assert diversity_losses([torch.randn(4, 6)])[0].item() == 0.0


def test_diversity_treats_other_members_as_constants():
    a = torch.randn(4, 6, requires_grad=True)
    b = torch.randn(4, 6, requires_grad=True)
    diversity_losses([a, b])[0].backward()
    assert a.grad is not None and a.grad.abs().sum() > 0
    assert b.grad is None


def test_alpha_mapping_range_and_monotonicity():
    lo, hi = 0.25, 0.75
    assert alpha_from_avg_grad(torch.tensor(0.0), lo, hi).item() == pytest.approx(lo)
    assert alpha_from_avg_grad(torch.tensor(50.0), lo, hi).item() == pytest.approx(hi, abs=1e-4)
    values = [alpha_from_avg_grad(torch.tensor(g), lo, hi).item() for g in (0.0, 0.1, 1.0, 5.0)]
    assert values == sorted(values)


def test_update_alpha_uses_mean_absolute_gradient():
    model = StubEnsemble(2)
    for parameter in model.alpha_grad_parameters():
        parameter.grad = torch.full_like(parameter, 0.3)
    update_alpha(model, 0.5, 1.0)
    expected = alpha_from_avg_grad(torch.tensor(0.3), 0.5, 1.0).item()
    assert model.alpha.item() == pytest.approx(expected, abs=1e-6)


def test_update_alpha_without_gradients_keeps_alpha():
    model = StubEnsemble(2, alpha=0.7)
    update_alpha(model, 0.5, 1.0)
    assert model.alpha.item() == pytest.approx(0.7)


def _manual_terms(y, c, labels, concepts, space):
    class_loss = [F.cross_entropy(v, labels) for v in y]
    concept_loss = [F.binary_cross_entropy_with_logits(v, concepts) for v in c]
    diversity = diversity_losses(c if space == "concepts" else y)
    return class_loss, concept_loss, diversity


def test_diverse_objective_on_concepts():
    model = StubEnsemble(3, alpha=0.7)
    y, c, labels, concepts = _batch()
    out = compute_losses(model, y, c, labels, concepts, LossConfig("diverse", lambda_c=2.0))
    ly, lc, d = _manual_terms(y, c, labels, concepts, "concepts")
    expected = max(ly) + 2.0 * (max(lc) - 0.7 * sum(d) / 3)
    assert out.total.item() == pytest.approx(expected.item(), abs=1e-5)
    assert out.member_total[1] == pytest.approx((ly[1] + 2.0 * (lc[1] - 0.7 * d[1])).item(), abs=1e-5)


def test_diverse_objective_on_labels():
    model = StubEnsemble(3, diversity_space="labels", alpha=0.7)
    y, c, labels, concepts = _batch()
    out = compute_losses(model, y, c, labels, concepts, LossConfig("diverse", lambda_c=2.0))
    ly, lc, d = _manual_terms(y, c, labels, concepts, "labels")
    expected = max(ly) + 2.0 * max(lc) - 0.7 * sum(d) / 3
    assert out.total.item() == pytest.approx(expected.item(), abs=1e-5)


def test_independent_objective_is_a_plain_sum_without_diversity_gradient():
    model = StubEnsemble(3)
    y, c, labels, concepts = _batch()
    out = compute_losses(model, y, c, labels, concepts, LossConfig("independent", lambda_c=2.0))
    ly, lc, d = _manual_terms(y, c, labels, concepts, "concepts")
    assert out.total.item() == pytest.approx((sum(ly) + 2.0 * sum(lc)).item(), abs=1e-5)
    # diversity is still reported ...
    assert out.diversity == pytest.approx([v.item() for v in d], abs=1e-5)
    # ... but alpha does not take part in the objective
    out.total.backward()
    assert model.alpha.grad is None


def test_regularisers_are_added_and_reported():
    model = StubEnsemble(2)
    y, c, labels, concepts = _batch(n=2)
    base = compute_losses(model, y, c, labels, concepts, LossConfig("independent"))
    config = LossConfig("independent", lambda_concept_l1=0.5, lambda_weight_l1=0.1)
    out = compute_losses(model, y, c, labels, concepts, config)
    concept_l1 = [torch.sigmoid(v).mean() for v in c]
    weight_l1 = [m.weight.abs().sum() for m in model.classifiers]
    expected = base.total + 0.5 * sum(concept_l1) / 2 + 0.1 * sum(weight_l1) / 2
    assert out.total.item() == pytest.approx(expected.item(), abs=1e-5)
    assert set(out.extras) == {"concept_l1", "weight_l1"}
    assert out.extras["weight_l1"] == pytest.approx([v.item() for v in weight_l1], abs=1e-5)


def test_loss_config_validation():
    with pytest.raises(ValueError):
        LossConfig("unknown")
    with pytest.raises(ValueError):
        LossConfig("diverse", alpha_min=1.0, alpha_max=0.5)
