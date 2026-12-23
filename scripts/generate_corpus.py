"""Generate the simulated deck-motion corpus (one Parquet file per realization)."""

import argparse
import sys
from pathlib import Path

from dmf.config import load_sim
from dmf.sim.generate import generate_corpus, realization_grid


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sim/corpus.yaml"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/corpus"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="print the grid size and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_sim(args.config)
    n_samples = int(round(cfg.duration_s * cfg.fs_hz))
    print(f"[corpus] {len(realization_grid(cfg))} realizations x {n_samples} samples -> {args.out}")
    if not args.dry_run:
        generate_corpus(cfg, args.out, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
