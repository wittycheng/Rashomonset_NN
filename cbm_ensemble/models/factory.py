"""Build ensembles from run configuration and load their checkpoints."""

from __future__ import annotations

from collections import OrderedDict
from typing import Mapping

import torch

from ..config import DEFAULT_BACKBONE, get_experiment
from .base import ConceptEnsemble
from .full import FullEnsemble, SharedEncoderEnsemble
from .lora import LoraEnsemble

ARCHITECTURES = ("lora", "full", "shared_encoder")


def build_model(architecture: str, num_models: int, num_classes: int, n_attributes: int,
                backbone_name: str = DEFAULT_BACKBONE, expand_dim: int = 0,
                lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.1,
                use_dora: bool = False, gradient_checkpointing: bool = False,
                freeze_backbone: bool = False) -> ConceptEnsemble:
    """Instantiate an ensemble of the given architecture.

    LoRA options are ignored by the other architectures; ``freeze_backbone`` is
    ignored by the LoRA ensemble, whose backbone is always frozen.
    """
    if architecture == "lora":
        return LoraEnsemble(
            num_models, num_classes, n_attributes, backbone_name, expand_dim,
            lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            use_dora=use_dora, gradient_checkpointing=gradient_checkpointing,
        )
    if architecture == "full":
        return FullEnsemble(
            num_models, num_classes, n_attributes, backbone_name, expand_dim,
            freeze_backbone=freeze_backbone, gradient_checkpointing=gradient_checkpointing,
        )
    if architecture == "shared_encoder":
        if gradient_checkpointing:
            raise NotImplementedError(
                "Gradient checkpointing is not available for the shared-encoder (C2Y) ensemble."
            )
        return SharedEncoderEnsemble(
            num_models, num_classes, n_attributes, backbone_name, expand_dim,
            freeze_backbone=freeze_backbone,
        )
    raise ValueError(f"Unknown architecture '{architecture}'. Valid choices: {ARCHITECTURES}")


def build_model_from_args(args, num_classes: int, n_attributes: int) -> ConceptEnsemble:
    """Build the ensemble described by a parsed command line / saved run config."""
    return build_model(
        get_experiment(args.exp).architecture,
        num_models=args.num_models,
        num_classes=num_classes,
        n_attributes=n_attributes,
        backbone_name=args.vit_model_name,
        expand_dim=getattr(args, "expand_dim", 0),
        lora_r=getattr(args, "lora_r", 8),
        lora_alpha=getattr(args, "lora_alpha", 16),
        lora_dropout=getattr(args, "lora_dropout", 0.1),
        use_dora=getattr(args, "use_dora", False),
        gradient_checkpointing=getattr(args, "gradient_checkpointing", False),
        freeze_backbone=getattr(args, "freeze_backbone", False),
    )


def convert_legacy_state(state) -> Mapping[str, torch.Tensor]:
    """Normalise a checkpoint to a single ``state_dict``.

    Older code saved the ``random`` baseline as a *list* of per-member state
    dicts. They are merged into the :class:`FullEnsemble` layout
    (``branches.<i>.<key>``). Any other checkpoint is returned unchanged.
    """
    if not isinstance(state, (list, tuple)):
        return state
    merged = OrderedDict()
    for index, member_state in enumerate(state):
        for key, value in member_state.items():
            merged[f"branches.{index}.{key}"] = value
    return merged


def load_weights(model: ConceptEnsemble, path: str, map_location=None) -> ConceptEnsemble:
    """Load ensemble weights saved by the trainer (``best_model.pth``) into ``model``.

    Every weight in the file must match the model. The only key allowed to be
    absent is ``alpha``, which legacy list-style checkpoints do not contain.
    """
    state = convert_legacy_state(torch.load(path, map_location=map_location))
    result = model.load_state_dict(state, strict=False)
    missing = [key for key in result.missing_keys if key != "alpha"]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint {path} does not match the model.\n"
            f"  missing keys: {missing[:8]}{' ...' if len(missing) > 8 else ''}\n"
            f"  unexpected keys: {result.unexpected_keys[:8]}"
            f"{' ...' if len(result.unexpected_keys) > 8 else ''}\n"
            "Check that --exp, --num_models, --vit_model_name, the LoRA options and the "
            "dataset sizes are the ones used for training."
        )
    return model
