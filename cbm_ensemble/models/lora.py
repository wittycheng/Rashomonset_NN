"""The LoRA ensemble: one frozen backbone, one LoRA adapter and head per member.

This is the primary architecture of the package (experiments ``Lora`` and
``Lora_random``). All members share the pretrained backbone weights, which stay
frozen; member ``i`` owns a LoRA adapter named ``lora_<i>``, a set of
per-concept heads and a C -> Y classifier. Only adapters and heads are trained,
so an ensemble of ten members costs a small fraction of ten fine-tuned networks.
"""

from __future__ import annotations

import os
from typing import Iterator, List, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, LoraModel
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from ..config import DEFAULT_BACKBONE
from .backbones import extract_features, get_backbone
from .base import ConceptEnsemble
from .layers import MLP


class LoraEnsemble(ConceptEnsemble):
    """Shared frozen backbone with ``num_models`` independent LoRA adapters.

    Parameters
    ----------
    num_models, num_classes, n_attributes:
        Ensemble size, number of class labels and size of the concept vector.
    backbone_name:
        Key of a registered backbone (see :mod:`cbm_ensemble.models.backbones`).
    expand_dim:
        Hidden width of the heads; ``0`` makes them single linear layers.
    lora_r, lora_alpha, lora_dropout, use_dora:
        LoRA hyper-parameters, passed to ``peft.LoraConfig``. ``use_dora``
        switches to weight-decomposed adapters (DoRA).
    gradient_checkpointing:
        Recompute each member's activations during the backward pass instead of
        storing them. Lowers peak memory at the cost of extra compute.
    """

    def __init__(self, num_models: int, num_classes: int, n_attributes: int,
                 backbone_name: str = DEFAULT_BACKBONE, expand_dim: int = 0,
                 lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.1,
                 use_dora: bool = False, gradient_checkpointing: bool = False):
        super().__init__(num_models)
        spec = get_backbone(backbone_name)
        self.backbone_name = backbone_name
        self.gradient_checkpointing = gradient_checkpointing
        self.use_pooler = spec.use_pooler

        self.shared_backbone = spec.load()
        feature_dim = spec.feature_dim(self.shared_backbone)
        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(spec.lora_targets),
            use_dora=use_dora,
        )

        # LoraModel injects the adapter layers into `shared_backbone` in place
        # and freezes every non-adapter weight. Further adapters are added
        # through the backbone's transformers/PEFT integration (`add_adapter`),
        # which also enables `save_pretrained` to write adapter-only files.
        self.adapter_set = [f"lora_{i}" for i in range(num_models)]
        self.lora_models = LoraModel(self.shared_backbone, lora_config, self.adapter_set[0])
        for adapter_name in self.adapter_set[1:]:
            self.lora_models.add_adapter(adapter_config=lora_config, adapter_name=adapter_name)
        # `add_adapter` sets this flag; set it as well for a one-member ensemble
        # so that `save_pretrained` writes the adapter rather than the backbone.
        self.shared_backbone._hf_peft_config_loaded = True

        self.final_heads = nn.ModuleList(
            nn.ModuleDict({
                "concept_head": nn.ModuleList(
                    MLP(feature_dim, 1, expand_dim) for _ in range(n_attributes)
                ),
                "classifier": MLP(n_attributes, num_classes, expand_dim),
            })
            for _ in range(num_models)
        )
        self._register_alpha()
        self._lora_parameters = [
            p for name, p in self.lora_models.named_parameters() if "lora_" in name
        ]
        self._activate_all()

    # ------------------------------------------------------------------ adapters
    def _activate_all(self) -> None:
        """Mark every adapter active and trainable.

        PEFT's ``set_adapter`` turns ``requires_grad`` off for the adapters it
        deactivates, so after running members one at a time all adapters are
        re-enabled explicitly; otherwise only the last one would be trained.
        """
        self.lora_models.set_adapter(self.adapter_set)
        for parameter in self._lora_parameters:
            parameter.requires_grad = True

    def _member_features(self, x: torch.Tensor, index: int) -> torch.Tensor:
        self.lora_models.set_adapter(self.adapter_set[index])
        return extract_features(self.lora_models(x), self.use_pooler)

    def _member_forward(self, x: torch.Tensor, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self._member_features(x, index)
        head = self.final_heads[index]
        concepts = torch.cat([fc(features) for fc in head["concept_head"]], dim=1)
        class_logits = head["classifier"](concepts)
        # Restored here (not only in `forward`) because with gradient
        # checkpointing this function runs again during the backward pass.
        self._activate_all()
        return class_logits, concepts

    def _checkpointed_member_forward(self, x: torch.Tensor, index: int):
        # By default the recomputation in the backward pass stops as soon as the
        # activations it needs exist, which would skip the `_activate_all()` at
        # the end of `_member_forward` and leave a single adapter trainable.
        # Early stopping is therefore disabled for these calls.
        with set_checkpoint_early_stop(False):
            return checkpoint(self._member_forward, x, index, use_reentrant=False)

    # ----------------------------------------------------------------- interface
    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        class_logits, concept_logits = [], []
        for index in range(self.num_models):
            if self.gradient_checkpointing and torch.is_grad_enabled():
                y, c = self._checkpointed_member_forward(x, index)
            else:
                y, c = self._member_forward(x, index)
            class_logits.append(y)
            concept_logits.append(c)
        return class_logits, concept_logits

    def member_concepts(self, x: torch.Tensor, index: int) -> torch.Tensor:
        features = self._member_features(x, index)
        concepts = torch.cat(
            [fc(features) for fc in self.final_heads[index]["concept_head"]], dim=1
        )
        self._activate_all()
        return concepts

    def member_classifier(self, index: int) -> nn.Module:
        return self.final_heads[index]["classifier"]

    def alpha_grad_parameters(self) -> Iterator[nn.Parameter]:
        for head in self.final_heads:
            yield from head["concept_head"].parameters()

    def train(self, mode: bool = True) -> "LoraEnsemble":
        """Set training mode for the heads; the backbone always stays in eval mode.

        The adapter layers live inside the backbone, so their dropout is
        inactive as well (``lora_dropout`` has no effect during training).
        This is the behaviour of the research code the method was developed
        with and is kept for reproducibility.
        """
        super().train(mode)
        self.shared_backbone.eval()
        return self

    # -------------------------------------------------------------------- export
    def export_members(self, out_dir: str) -> None:
        """Write each member to ``<out_dir>/lora_<i>/``.

        Each folder holds the adapter in PEFT format (``adapter_config.json``,
        ``adapter_model.safetensors``) and the member's heads
        (``final_head.pth``), i.e. everything needed besides the public
        backbone weights to run that member on its own.
        """
        for index, adapter_name in enumerate(self.adapter_set):
            member_dir = os.path.join(out_dir, adapter_name)
            os.makedirs(member_dir, exist_ok=True)
            self.lora_models.set_adapter(adapter_name)
            self.lora_models.save_pretrained(member_dir)
            torch.save(self.final_heads[index].state_dict(), os.path.join(member_dir, "final_head.pth"))
        self._activate_all()
