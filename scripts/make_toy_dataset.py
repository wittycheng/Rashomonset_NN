#!/usr/bin/env python
"""Write a small synthetic concept dataset (for smoke tests and the quickstart).

Example:
    python scripts/make_toy_dataset.py --out /tmp/toy --n_attributes 6 --n_classes 4
    cbm-train --exp Lora --dataname custom --data_dir /tmp/toy \
        --n_attributes 6 --n_classes 4 --num_models 3 --epochs 2 --log_dir runs/toy
"""

import argparse

from cbm_ensemble.data import make_toy_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Directory to create the dataset in.")
    parser.add_argument("--n_attributes", type=int, default=6)
    parser.add_argument("--n_classes", type=int, default=4)
    parser.add_argument("--samples_per_split", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    path = make_toy_dataset(args.out, args.n_attributes, args.n_classes,
                            args.samples_per_split, args.image_size, args.seed)
    print(f"Toy dataset written to {path}\n"
          f"Use: --dataname custom --data_dir {path} "
          f"--n_attributes {args.n_attributes} --n_classes {args.n_classes}")


if __name__ == "__main__":
    main()
