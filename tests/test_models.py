"""Architectures: shapes, the ConceptEnsemble contract and checkpoint compatibility."""

import os

import pytest
import torch

from cbm_ensemble.models import (
    FC,
    MLP,
    FullEnsemble,
    LoraEnsemble,
    SharedEncoderEnsemble,
    build_model,
    convert_legacy_state,
    get_backbone,
    load_weights,
)

from .conftest import IMAGE_SIZE, N_ATTRIBUTES, N_CLASSES, TINY, TINY_POOLER

N = 3


def _build(architecture, **kwargs):
    return build_model(architecture, N, N_CLASSES, N_ATTRIBUTES, backbone_name=TINY, **kwargs)


def _images(batch=4):
    return torch.randn(batch, 3, IMAGE_SIZE, IMAGE_SIZE)


def _randomise_adapters(model):
    """LoRA's B matrices start at zero, which makes all members identical."""
    with torch.no_grad():
        for name, parameter in model.lora_models.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.5)


@pytest.mark.parametrize("architecture", ["lora", "full", "shared_encoder"])
def test_forward_shapes(architecture):
    model = _build(architecture).eval()
    class_logits, concept_logits = model(_images())
    assert len(class_logits) == len(concept_logits) == N
    for y, c in zip(class_logits, concept_logits):
        assert y.shape == (4, N_CLASSES)
        assert c.shape == (4, N_ATTRIBUTES)


@pytest.mark.parametrize("architecture", ["lora", "full", "shared_encoder"])
def test_member_accessors_agree_with_forward(architecture):
    model = _build(architecture).eval()
    if architecture == "lora":
        _randomise_adapters(model)
    x = _images()
    with torch.no_grad():
        class_logits, concept_logits = model(x)
        for i in range(N):
            concepts = model.member_concepts(x, i)
            assert torch.allclose(concepts, concept_logits[i], atol=1e-6)
            assert torch.allclose(model.member_classify(concepts, i), class_logits[i], atol=1e-6)


def test_lora_members_use_their_own_adapter():
    model = _build("lora").eval()
    _randomise_adapters(model)
    x = _images()
    with torch.no_grad():
        first, second = model.member_concepts(x, 0), model.member_concepts(x, 1)
        # same heads on both members: any remaining difference comes from the adapters
        model.final_heads[1].load_state_dict(model.final_heads[0].state_dict())
        assert not torch.allclose(first, model.member_concepts(x, 1), atol=1e-4)
        assert not torch.allclose(first, second, atol=1e-4)


def test_shared_encoder_flags_and_shared_concepts():
    model = _build("shared_encoder").eval()
    assert model.shares_concepts and model.diversity_space == "labels"
    _, concept_logits = model(_images())
    assert concept_logits[0] is concept_logits[1]


def test_state_dict_keys_are_stable():
    """These key names are the checkpoint format; changing them breaks old checkpoints."""
    lora = set(_build("lora").state_dict())
    assert {"alpha", "final_heads.0.concept_head.0.linear.weight",
            "final_heads.2.classifier.linear.bias"} <= lora
    assert any(k.startswith("shared_backbone.") and "lora_A.lora_1" in k for k in lora)

    full = set(_build("full").state_dict())
    assert {"alpha", "branches.0.model_x_to_c.all_fc.0.fc.weight",
            "branches.2.model_c_to_y.linear.weight"} <= full
    assert any(k.startswith("branches.1.model_x_to_c.model.") for k in full)

    shared = set(_build("shared_encoder").state_dict())
    assert {"alpha", "model_x_to_c.all_fc.0.fc.weight",
            "branches_c_to_y.2.model_c_to_y.linear.weight"} <= shared


def test_lora_only_adapters_and_heads_are_trainable():
    model = _build("lora")
    for name, parameter in model.named_parameters():
        is_adapter_or_head = "lora_" in name or name.startswith("final_heads") or name == "alpha"
        assert parameter.requires_grad == is_adapter_or_head, name


def test_lora_training_step_updates_every_adapter_but_not_the_backbone():
    model = _build("lora").train()
    backbone_before = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    adapters_before = {n: p.clone() for n, p in model.named_parameters() if "lora_B" in n}
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)

    class_logits, concept_logits = model(_images())
    (sum(y.sum() for y in class_logits) + sum(c.sum() for c in concept_logits)).backward()
    optimizer.step()

    for name, parameter in model.named_parameters():
        if name in backbone_before:
            assert torch.equal(parameter, backbone_before[name]), name
    for i in range(N):
        changed = [not torch.equal(p, adapters_before[n]) for n, p in model.named_parameters()
                   if "lora_B" in n and f"lora_{i}." in n]
        assert changed and all(changed), f"adapter {i} was not updated"


def test_lora_backbone_stays_in_eval_mode():
    model = _build("lora").train()
    assert model.training and not model.shared_backbone.training
    assert model.final_heads.training


@pytest.mark.parametrize("architecture", ["lora", "full"])
def test_gradient_checkpointing_gives_identical_results(architecture):
    torch.manual_seed(0)
    plain = _build(architecture).train()
    checkpointed = _build(architecture, gradient_checkpointing=True).train()
    checkpointed.load_state_dict(plain.state_dict())
    if architecture == "full":  # make the comparison deterministic (dropout off)
        plain.eval(), checkpointed.eval()
    x = _images()
    grads = []
    for model in (plain, checkpointed):
        class_logits, concept_logits = model(x)
        loss = sum(y.pow(2).mean() for y in class_logits) + sum(c.pow(2).mean() for c in concept_logits)
        loss.backward()
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys() and grads[0]
    for name in grads[0]:
        assert torch.allclose(grads[0][name], grads[1][name], atol=1e-6), name
    if architecture == "lora":  # all adapters trainable again after the backward pass
        assert all(p.requires_grad for n, p in checkpointed.named_parameters() if "lora_" in n)


def test_pooler_backbone():
    model = build_model("lora", 2, N_CLASSES, N_ATTRIBUTES, backbone_name=TINY_POOLER).eval()
    assert model.use_pooler
    class_logits, _ = model(_images())
    assert class_logits[0].shape == (4, N_CLASSES)


def test_single_member_ensembles():
    for architecture in ("lora", "full", "shared_encoder"):
        model = build_model(architecture, 1, N_CLASSES, N_ATTRIBUTES, backbone_name=TINY).eval()
        class_logits, _ = model(_images())
        assert len(class_logits) == 1


def test_lora_export_members(tmp_path):
    for n in (1, 3):
        model = build_model("lora", n, N_CLASSES, N_ATTRIBUTES, backbone_name=TINY)
        out = tmp_path / f"n{n}"
        model.export_members(str(out))
        for i in range(n):
            files = set(os.listdir(out / f"lora_{i}"))
            assert {"adapter_config.json", "final_head.pth"} <= files
            assert any(f.startswith("adapter_model") for f in files)
            # adapter-only export: far smaller than the backbone itself
            assert not any(f.startswith("model.") or f.startswith("pytorch_model") for f in files)
        assert all(p.requires_grad for name, p in model.named_parameters() if "lora_" in name)


def test_expand_dim_adds_a_hidden_layer():
    assert MLP(8, 3)(torch.randn(2, 8)).shape == (2, 3)
    assert MLP(8, 3, expand_dim=16)(torch.randn(2, 8)).shape == (2, 3)
    assert FC(8, 1, expand_dim=16)(torch.randn(2, 8)).shape == (2, 1)
    model = build_model("lora", 2, N_CLASSES, N_ATTRIBUTES, backbone_name=TINY, expand_dim=8).eval()
    assert model(_images())[0][0].shape == (4, N_CLASSES)


def test_load_weights_roundtrip_and_mismatch(tmp_path):
    source = _build("lora")
    _randomise_adapters(source)
    path = str(tmp_path / "model.pth")
    torch.save(source.state_dict(), path)

    target = load_weights(_build("lora"), path).eval()
    x = _images()
    with torch.no_grad():
        assert torch.allclose(source.eval()(x)[0][0], target(x)[0][0], atol=1e-6)

    with pytest.raises(RuntimeError, match="does not match the model"):
        load_weights(build_model("lora", N + 1, N_CLASSES, N_ATTRIBUTES, backbone_name=TINY), path)


def test_legacy_list_checkpoint_is_converted(tmp_path):
    """The old 'random' baseline stored one state dict per member in a list."""
    source = _build("full").eval()
    legacy = [branch.state_dict() for branch in source.branches]
    assert set(convert_legacy_state(legacy)) == set(source.state_dict()) - {"alpha"}

    path = str(tmp_path / "legacy.pth")
    torch.save(legacy, path)
    target = load_weights(_build("full"), path).eval()
    x = _images()
    with torch.no_grad():
        for a, b in zip(source(x)[0], target(x)[0]):
            assert torch.allclose(a, b, atol=1e-6)


def test_build_model_rejects_unknown_names():
    with pytest.raises(ValueError):
        build_model("nope", N, N_CLASSES, N_ATTRIBUTES, backbone_name=TINY)
    with pytest.raises(KeyError):
        get_backbone("not/registered")
    with pytest.raises(NotImplementedError):
        _build("shared_encoder", gradient_checkpointing=True)


def test_builtin_backbones_are_registered():
    for name in ("timm/vit_small_patch16_224.augreg_in21k_ft_in1k", "google/vit-base-patch16-224",
                 "microsoft/swin-tiny-patch4-window7-224", "facebook/dinov2-small"):
        assert get_backbone(name).lora_targets
    assert isinstance(_build("full"), FullEnsemble)
    assert isinstance(_build("lora"), LoraEnsemble)
    assert isinstance(_build("shared_encoder"), SharedEncoderEnsemble)
