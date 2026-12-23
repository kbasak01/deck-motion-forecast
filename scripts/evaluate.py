"""Score trained checkpoints: accuracy, prediction intervals and quiescent-window detection.

Closed-form models have no checkpoint and are re-solved on the training split.
"""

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
    parser.add_argument("--regimes", nargs="+", help="default: from the config")
    parser.add_argument("--no-quiescence", action="store_true", help="skip the detector scores")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_experiment(
        load_experiment(args.config),
        args.corpus,
        results_dir=args.results_dir,
        regimes=args.regimes,
        device=args.device,
        checkpoint_root=args.checkpoints,
        from_checkpoints=True,
        with_quiescence=not args.no_quiescence,
        batch_size=args.batch_size,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
