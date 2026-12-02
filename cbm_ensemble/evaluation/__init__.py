"""Post-training analysis of an ensemble.

* :func:`evaluate_accuracy` - class / concept / ensemble accuracy per split
* :func:`evaluate_similarity` - how much the members' predictions agree
* :func:`evaluate_concept_importance` - which concepts each member relies on
* :func:`evaluate_run` - load a run directory and execute any of the above
"""

from .accuracy import evaluate_accuracy
from .importance import (
    cosine_matrix,
    evaluate_concept_importance,
    member_concept_importance,
    top_k_union,
)
from .runner import TASKS, evaluate_run, resolve_run_config
from .similarity import (
    cka,
    collect_predictions,
    evaluate_similarity,
    gram_linear,
    gram_rbf,
    prediction_similarity,
)

__all__ = [
    "TASKS",
    "cka",
    "collect_predictions",
    "cosine_matrix",
    "evaluate_accuracy",
    "evaluate_concept_importance",
    "evaluate_run",
    "evaluate_similarity",
    "gram_linear",
    "gram_rbf",
    "member_concept_importance",
    "prediction_similarity",
    "resolve_run_config",
    "top_k_union",
]
