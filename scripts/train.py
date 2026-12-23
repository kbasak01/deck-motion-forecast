"""Fit every model of an experiment config, score the test splits and write the tables."""

import argparse
import sys
from pathlib import Path

import torch

from dmf.config import load_experiment
from dmf.train.experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path("artifacts/corpus"))
    parser.add_argument("--checkpoints", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", help="default: from the config")
    parser.add_argument("--regimes", nargs="+", help="default: from the config")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_experiment(
        load_experiment(args.config),
        args.corpus,
        results_dir=args.results_dir,
        seeds=args.seeds,
        regimes=args.regimes,
        device=args.device,
        checkpoint_root=args.checkpoints,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
