"""cbm_ensemble: diverse ensembles of Concept Bottleneck Models (CBMs).

Each ensemble member predicts human-interpretable concepts from an image
(X -> C) and then the class label from those concepts (C -> Y). The package
trains several members jointly so that they are accurate *and* disagree with
each other in concept space, and provides tools to evaluate the result.

Sub-packages
------------
``data``        dataset preparation and loaders
``models``      ensemble architectures (LoRA, full, shared-encoder)
``training``    loss functions, the epoch loop and the trainer
``evaluation``  accuracy, prediction-similarity and SHAP concept-importance
``cli``         command-line entry points (``cbm-train``, ``cbm-eval``)
"""

__version__ = "1.0.0"
