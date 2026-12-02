"""Ensemble architectures.

All of them implement :class:`ConceptEnsemble`; use :func:`build_model` (or
:func:`build_model_from_args`) to create one and :func:`load_weights` to
restore a trained checkpoint.
"""

from .backbones import BackboneSpec, ConceptEncoder, backbone_names, get_backbone, register_backbone
from .base import ConceptEnsemble
from .factory import ARCHITECTURES, build_model, build_model_from_args, convert_legacy_state, load_weights
from .full import CBMBranch, FullEnsemble, SharedEncoderEnsemble
from .layers import FC, MLP
from .lora import LoraEnsemble

__all__ = [
    "ARCHITECTURES",
    "BackboneSpec",
    "CBMBranch",
    "ConceptEncoder",
    "ConceptEnsemble",
    "FC",
    "FullEnsemble",
    "LoraEnsemble",
    "MLP",
    "SharedEncoderEnsemble",
    "backbone_names",
    "build_model",
    "build_model_from_args",
    "convert_legacy_state",
    "get_backbone",
    "load_weights",
    "register_backbone",
]
