"""Calibrate the trained interval heads with split conformal prediction and re-score them."""

import argparse
import sys
from pathlib import Path

import torch

from dmf.config import load_experiment
from dmf.eval.conformal import CONFORMAL_MAX_WINDOWS
from dmf.eval.conformal_runner import run_conformal


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiment/probabilistic.yaml")
    )
    parser.add_argument("--corpus", type=Path, default=Path("artifacts/corpus"))
    parser.add_argument("--checkpoints", type=Path, default=Path("artifacts/checkpoints"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/conformal"))
    parser.add_argument("--regimes", nargs="+", help="default: from the config")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--max-windows", type=int, default=CONFORMAL_MAX_WINDOWS)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    written = run_conformal(
        load_experiment(args.config),
        args.corpus,
        out_root=args.results_dir,
        regimes=args.regimes,
        alpha=args.alpha,
        checkpoint_root=args.checkpoints,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_windows=args.max_windows,
    )
    for path in written.values():
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
