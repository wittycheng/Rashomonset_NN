"""Command line: train an ensemble (``cbm-train`` / ``python -m cbm_ensemble.cli.train``)."""

from __future__ import annotations

import argparse
import os
from typing import Optional, Sequence

from ..config import DATA_ROOT_ENV, DEFAULT_BACKBONE, EXPERIMENTS
from ..data import dataset_names


def build_parser() -> argparse.ArgumentParser:
    experiments = "\n".join(f"  {name:<12} {spec.description}" for name, spec in EXPERIMENTS.items())
    parser = argparse.ArgumentParser(
        prog="cbm-train",
        description="Train an ensemble of concept bottleneck models.",
        epilog=f"Experiment types (--exp):\n{experiments}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    run = parser.add_argument_group("run")
    run.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS), help="Experiment type (see below).")
    run.add_argument("--log_dir", required=True, help="Output directory for checkpoints and logs.")
    run.add_argument("--seed", type=int, default=1, help="Random seed (default: 1).")
    run.add_argument("--device", default=None, help="Torch device, e.g. 'cuda' or 'cpu' (default: auto).")

    data = parser.add_argument_group("data")
    data.add_argument("--dataname", required=True, choices=dataset_names(), help="Dataset name.")
    data.add_argument("--data_root", default=None,
                      help=f"Directory containing the dataset folders (default: ${DATA_ROOT_ENV}).")
    data.add_argument("--data_dir", default=None,
                      help="Dataset folder, absolute or relative to the data root "
                           "(default: the dataset's standard folder name).")
    data.add_argument("--n_attributes", type=int, default=None,
                      help="Number of concepts (required for 'custom'; otherwise taken from the dataset).")
    data.add_argument("--n_classes", type=int, default=None,
                      help="Number of classes (required for 'custom'; otherwise taken from the dataset).")
    data.add_argument("--batch_size", type=int, default=64, help="Mini-batch size (default: 64).")
    data.add_argument("--num_workers", type=int, default=4, help="Data-loading worker processes (default: 4).")
    data.add_argument("--resolution", type=int, default=224, help="Input image size in pixels (default: 224).")

    model = parser.add_argument_group("model")
    model.add_argument("--num_models", type=int, default=10, help="Number of ensemble members (default: 10).")
    model.add_argument("--vit_model_name", default=DEFAULT_BACKBONE,
                       help=f"Backbone (default: {DEFAULT_BACKBONE}).")
    model.add_argument("--expand_dim", type=int, default=0,
                       help="Hidden width of concept/classifier heads; 0 = linear heads (default: 0).")
    model.add_argument("--lora_r", type=int, default=8, help="LoRA rank (default: 8).")
    model.add_argument("--lora_alpha", type=int, default=16, help="LoRA scaling factor (default: 16).")
    model.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout (default: 0.1).")
    model.add_argument("--use_dora", action="store_true", help="Use DoRA (weight-decomposed) adapters.")
    model.add_argument("--freeze_backbone", action="store_true",
                       help="X2C/random/C2Y only: train the heads but keep backbone weights fixed.")
    model.add_argument("--gradient_checkpointing", action="store_true",
                       help="Trade compute for memory by recomputing activations in the backward pass.")

    objective = parser.add_argument_group("objective")
    objective.add_argument("--lambda_c_acc", type=float, default=1.0,
                           help="Weight of the concept loss relative to the class loss (default: 1).")
    objective.add_argument("--alpha_min", type=float, default=0.5,
                           help="Lower bound of the adaptive diversity weight (default: 0.5).")
    objective.add_argument("--alpha_max", type=float, default=1.0,
                           help="Upper bound of the adaptive diversity weight (default: 1.0).")
    objective.add_argument("--lambda_concept_l1", type=float, default=0.0,
                           help="L1 penalty on predicted concept probabilities (default: 0 = off).")
    objective.add_argument("--lambda_weight_l1", type=float, default=0.0,
                           help="L1 penalty on the concept-to-class weights (default: 0 = off).")

    optim = parser.add_argument_group("optimisation")
    optim.add_argument("--epochs", "-e", type=int, default=500, help="Maximum number of epochs (default: 500).")
    optim.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate (default: 1e-4).")
    optim.add_argument("--weight_decay", type=float, default=0.0, help="Adam weight decay (default: 0).")
    optim.add_argument("--scheduler_step", type=int, default=10,
                       help="Epochs between learning-rate decays (default: 10).")
    optim.add_argument("--scheduler_gamma", type=float, default=0.9,
                       help="Learning-rate decay factor (default: 0.9).")
    optim.add_argument("--patience", type=int, default=30,
                       help="Stop after this many epochs without validation improvement (default: 30).")
    optim.add_argument("--acc_earlystop", action="store_true",
                       help="Select the best epoch by validation ensemble accuracy instead of validation loss.")
    optim.add_argument("--test_folds", type=int, default=3,
                       help="Number of test-set folds used for the reported mean ± std (default: 3).")

    ckpt = parser.add_argument_group("checkpoints")
    ckpt.add_argument("--resume", action="store_true", help="Continue from the latest checkpoint.")
    ckpt.add_argument("--checkpoint_path", default=None,
                      help="Directory to resume from (default: --log_dir).")
    ckpt.add_argument("--save_traj", action="store_true", help="Also keep the weights of every 10th epoch.")

    wb = parser.add_argument_group("Weights & Biases (optional)")
    wb.add_argument("--wandb", action="store_true", help="Log metrics to Weights & Biases.")
    wb.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT", "cbm-ensemble"))
    wb.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"))
    wb.add_argument("--wandb_tags", nargs="*", default=[], help="Extra tags (space separated).")
    wb.add_argument("--wandb_notes", default="", help="Free-form notes for the run.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    from ..training import train

    summary = train(args)
    print(f"Done. Best epoch: {summary['best_epoch']}. Results in {args.log_dir}")


if __name__ == "__main__":
    main()
