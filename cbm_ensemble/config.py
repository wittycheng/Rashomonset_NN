"""Central configuration: experiment presets and data-root resolution.

Nothing in this module is machine specific. The only path the package needs
from the user is the *data root*, the directory under which each dataset lives
in its own sub-directory. It is given with ``--data_root`` or with the
``CBM_DATA_ROOT`` environment variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

#: Environment variable that provides the default for ``--data_root``.
DATA_ROOT_ENV = "CBM_DATA_ROOT"

#: Backbone used when ``--vit_model_name`` is not given.
DEFAULT_BACKBONE = "timm/vit_small_patch16_224.augreg_in21k_ft_in1k"


@dataclass(frozen=True)
class ExperimentSpec:
    """An experiment preset: which architecture to build and how to train it.

    Attributes
    ----------
    name:
        Value accepted by ``--exp``.
    architecture:
        ``"lora"`` (frozen shared backbone, one LoRA adapter per member),
        ``"full"`` (one complete fine-tuned network per member) or
        ``"shared_encoder"`` (one X -> C network, one C -> Y head per member).
    objective:
        ``"diverse"`` (worst-member loss minus an adaptively weighted
        diversity term) or ``"independent"`` (plain sum of member losses).
    description:
        One-line summary shown in ``--help``.
    """

    name: str
    architecture: str
    objective: str
    description: str


EXPERIMENTS: Dict[str, ExperimentSpec] = {
    spec.name: spec
    for spec in (
        ExperimentSpec(
            "Lora", "lora", "diverse",
            "Primary method: shared frozen backbone, per-member LoRA adapters, diversity objective.",
        ),
        ExperimentSpec(
            "Lora_random", "lora", "independent",
            "Baseline: same LoRA architecture, members trained independently (no diversity term).",
        ),
        ExperimentSpec(
            "X2C", "full", "diverse",
            "Fully independent X->C->Y networks trained with the diversity objective.",
        ),
        ExperimentSpec(
            "random", "full", "independent",
            "Standard deep-ensemble baseline: independent networks, independent losses.",
        ),
        ExperimentSpec(
            "C2Y", "shared_encoder", "diverse",
            "One shared X->C encoder, per-member C->Y heads, diversity on class predictions.",
        ),
    )
}


def get_experiment(name: str) -> ExperimentSpec:
    """Return the preset registered under ``name`` (raises ``KeyError`` with the valid names)."""
    try:
        return EXPERIMENTS[name]
    except KeyError:
        raise KeyError(
            f"Unknown experiment '{name}'. Valid choices: {sorted(EXPERIMENTS)}"
        ) from None


def resolve_data_dir(data_dir: str, data_root: Optional[str] = None) -> str:
    """Turn a dataset directory into an absolute path.

    An absolute ``data_dir`` is returned unchanged. A relative one is joined
    onto ``data_root`` or, if that is not given, onto ``$CBM_DATA_ROOT``.
    """
    if os.path.isabs(data_dir):
        return data_dir
    root = data_root or os.environ.get(DATA_ROOT_ENV)
    if not root:
        raise ValueError(
            f"'{data_dir}' is a relative dataset directory, so a data root is required. "
            f"Pass --data_root or set the {DATA_ROOT_ENV} environment variable."
        )
    return os.path.join(os.path.abspath(os.path.expanduser(root)), data_dir)
