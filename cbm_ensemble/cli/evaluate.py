"""Command line: evaluate a trained ensemble (``cbm-eval`` / ``python -m cbm_ensemble.cli.evaluate``)."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from ..config import DATA_ROOT_ENV, EXPERIMENTS
from ..data import dataset_names

TASK_CHOICES = ("accuracy", "similarity", "shap", "all")

# Options that describe the trained model. They normally come from the run's
# config.json; given on the command line they override it.
_RUN_OPTIONS = ("exp", "dataname", "data_root", "data_dir", "n_attributes", "n_classes",
                "num_models", "vit_model_name", "expand_dim", "lora_r", "lora_alpha", "use_dora")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cbm-eval",
        description="Evaluate a trained ensemble: accuracy, member similarity and SHAP concept importance.",
        epilog="Model and dataset options are read from <log_dir>/config.json. Pass them explicitly "
               "only to override it, or for run directories that have no config.json.",
    )
    parser.add_argument("--log_dir", required=True, help="Run directory produced by cbm-train.")
    parser.add_argument("--task", default="all", choices=TASK_CHOICES, help="What to compute (default: all).")
    parser.add_argument("--checkpoint", default=None, help="Weights file (default: <log_dir>/best_model.pth).")
    parser.add_argument("--output_dir", default=None, help="Where to write results (default: --log_dir).")
    parser.add_argument("--batch_size", "-b", type=int, default=32, help="Inference batch size (default: 32).")
    parser.add_argument("--num_workers", type=int, default=4, help="Data-loading workers (default: 4).")
    parser.add_argument("--resolution", type=int, default=224, help="Input image size (default: 224).")
    parser.add_argument("--device", default=None, help="Torch device (default: auto).")
    parser.add_argument("--folds", type=int, default=3, help="Test folds for mean ± std (default: 3).")
    parser.add_argument("--shap_samples", type=int, default=250,
                        help="Images used as SHAP background and explained points (default: 250).")
    parser.add_argument("--shap_nsamples", type=int, default=250,
                        help="Kernel SHAP coalitions per explained point (default: 250).")

    run = parser.add_argument_group("overrides of config.json")
    run.add_argument("--exp", default=None, choices=sorted(EXPERIMENTS))
    run.add_argument("--dataname", default=None, choices=dataset_names())
    run.add_argument("--data_root", default=None, help=f"Default: config.json, then ${DATA_ROOT_ENV}.")
    run.add_argument("--data_dir", default=None)
    run.add_argument("--n_attributes", type=int, default=None)
    run.add_argument("--n_classes", type=int, default=None)
    run.add_argument("--num_models", type=int, default=None)
    run.add_argument("--vit_model_name", default=None)
    run.add_argument("--expand_dim", type=int, default=None)
    run.add_argument("--lora_r", type=int, default=None)
    run.add_argument("--lora_alpha", type=int, default=None)
    run.add_argument("--use_dora", action="store_true", default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    from ..evaluation import TASKS, evaluate_run

    evaluate_run(
        args.log_dir,
        tasks=TASKS if args.task == "all" else (args.task,),
        overrides={key: getattr(args, key) for key in _RUN_OPTIONS},
        batch_size=args.batch_size,
        folds=args.folds,
        shap_samples=args.shap_samples,
        shap_nsamples=args.shap_nsamples,
        num_workers=args.num_workers,
        resolution=args.resolution,
        device=args.device,
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
    )
    print(f"Done. Results in {args.output_dir or args.log_dir}")


if __name__ == "__main__":
    main()
