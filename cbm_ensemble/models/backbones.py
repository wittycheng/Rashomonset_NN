"""Image backbones and the X -> C concept encoder built on top of them.

A backbone is described by a :class:`BackboneSpec` held in a registry keyed by
its Hugging Face model name. To support a new backbone, register a spec for it
with :func:`register_backbone`; nothing else in the package needs to change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import torch
import torch.nn as nn

from ..config import DEFAULT_BACKBONE
from .layers import FC


@dataclass(frozen=True)
class BackboneSpec:
    """How to load a backbone and attach heads / LoRA adapters to it.

    Attributes
    ----------
    name:
        Registry key; for the built-in entries the Hugging Face model id.
    load:
        Zero-argument callable returning the backbone ``nn.Module``. Calling the
        module on an image batch must return an object with
        ``last_hidden_state`` (and ``pooler_output`` if ``use_pooler``).
    feature_dim:
        Callable mapping the loaded backbone to the size of its image feature.
    lora_targets:
        Names of the sub-modules that receive LoRA adapters (PEFT
        ``target_modules``).
    use_pooler:
        Use ``pooler_output`` as the image feature instead of the first
        (CLS) token of ``last_hidden_state``.
    """

    name: str
    load: Callable[[], nn.Module]
    feature_dim: Callable[[nn.Module], int]
    lora_targets: Tuple[str, ...]
    use_pooler: bool = False


_BACKBONES: Dict[str, BackboneSpec] = {}


def register_backbone(spec: BackboneSpec, overwrite: bool = False) -> None:
    """Add ``spec`` to the registry under ``spec.name``."""
    if spec.name in _BACKBONES and not overwrite:
        raise ValueError(f"Backbone '{spec.name}' is already registered.")
    _BACKBONES[spec.name] = spec


def get_backbone(name: str) -> BackboneSpec:
    """Return the spec registered under ``name``."""
    try:
        return _BACKBONES[name]
    except KeyError:
        raise KeyError(
            f"Unknown backbone '{name}'. Registered backbones: {sorted(_BACKBONES)}"
        ) from None


def backbone_names() -> Tuple[str, ...]:
    return tuple(_BACKBONES)


def extract_features(outputs, use_pooler: bool) -> torch.Tensor:
    """Image feature ``[B, D]`` from a Hugging Face vision model output."""
    return outputs.pooler_output if use_pooler else outputs.last_hidden_state[:, 0]


def _hf_loader(model_id: str, model_class: str = "AutoModel") -> Callable[[], nn.Module]:
    def load() -> nn.Module:
        import transformers

        return getattr(transformers, model_class).from_pretrained(model_id)

    return load


register_backbone(BackboneSpec(
    name=DEFAULT_BACKBONE,  # ViT-S/16 (timm weights through the transformers wrapper)
    load=_hf_loader(DEFAULT_BACKBONE),
    feature_dim=lambda m: m.timm_model.embed_dim,
    lora_targets=("qkv", "proj"),
))
register_backbone(BackboneSpec(
    name="google/vit-base-patch16-224",
    load=_hf_loader("google/vit-base-patch16-224", "ViTModel"),
    feature_dim=lambda m: m.config.hidden_size,
    # "out" matches no module of this model, so adapters are attached to
    # query/key/value only. It is kept so that adapter configs stay identical
    # to those of existing checkpoints.
    lora_targets=("query", "key", "value", "out"),
))
register_backbone(BackboneSpec(
    name="microsoft/swin-tiny-patch4-window7-224",
    load=_hf_loader("microsoft/swin-tiny-patch4-window7-224"),
    feature_dim=lambda m: 768,
    lora_targets=("query", "value"),
    use_pooler=True,
))
register_backbone(BackboneSpec(
    name="facebook/dinov2-small",
    load=_hf_loader("facebook/dinov2-small", "Dinov2Model"),
    feature_dim=lambda m: m.config.hidden_size,
    lora_targets=("query", "value"),
))


class ConceptEncoder(nn.Module):
    """X -> C network: a backbone followed by one small head per concept.

    ``forward`` returns concept *logits* of shape ``[B, n_attributes]``.
    """

    def __init__(self, backbone_name: str, n_attributes: int, expand_dim: int = 0,
                 freeze_backbone: bool = False):
        super().__init__()
        spec = get_backbone(backbone_name)
        self.model = spec.load()
        self.use_pooler = spec.use_pooler
        feature_dim = spec.feature_dim(self.model)
        self.all_fc = nn.ModuleList(
            FC(feature_dim, 1, expand_dim) for _ in range(n_attributes)
        )
        if freeze_backbone:
            for parameter in self.model.parameters():
                parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = extract_features(self.model(x), self.use_pooler)
        return torch.cat([fc(features) for fc in self.all_fc], dim=1)
