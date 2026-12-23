"""Child entry point for one benchmark configuration."""

import argparse
import json
import sys
from pathlib import Path

from dmf.deploy.bench import write_benchmark_json
from dmf.deploy.harness import job_from_payload, run_job


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(description="Measure one benchmark configuration.")
    parser.add_argument("--job", type=Path, required=True, help="Serialised BenchJob.")
    parser.add_argument("--out", type=Path, required=True, help="Where to write the result.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Measure one configuration and write its JSON fragment."""
    args = build_parser().parse_args(argv)
    job = job_from_payload(json.loads(args.job.read_text(encoding="utf-8")))
    write_benchmark_json((run_job(job),), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
