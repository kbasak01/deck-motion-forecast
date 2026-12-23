"""Export the TCN and LSTM models to ONNX, check parity, and measure latency."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from dmf.deploy.harness import BACKENDS
from dmf.deploy.pipeline import (
    build_jobs,
    export_targets,
    latency_sweep,
    parity_table,
    stability_table,
)
from dmf.deploy.targets import DEFAULT_CHECKPOINT_ROOT, DEFAULT_ONNX_DIR, DEFAULT_TARGETS
from dmf.eval.tables import write_table


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="export the checkpoints to ONNX")
    parser.add_argument("--parity", action="store_true", help="write parity.csv")
    parser.add_argument("--latency", action="store_true", help="write latency.csv, stability.csv")
    parser.add_argument("--threads", action="store_true", help="write the CPU thread sweep")
    parser.add_argument(
        "--target", nargs="+", choices=[t.key for t in DEFAULT_TARGETS], help="default: all"
    )
    parser.add_argument("--backend", nargs="+", choices=list(BACKENDS), default=list(BACKENDS))
    parser.add_argument("--torch-device", nargs="+", default=["cpu", "cuda"])
    parser.add_argument("--thread-counts", type=int, nargs="+", default=[1, 2, 4, 8, 18])
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--timed", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=2, help="sweeps; 2 gives stability.csv")
    parser.add_argument("--checkpoints", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--onnx-dir", type=Path, default=DEFAULT_ONNX_DIR)
    parser.add_argument("--out-dir", type=Path, default=Path("results/latency"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stages = (args.export, args.parity, args.latency, args.threads)
    if not any(stages):
        args.export = args.parity = args.latency = args.threads = True
    targets = tuple(t for t in DEFAULT_TARGETS if args.target is None or t.key in args.target)
    common = {
        "onnx_dir": args.onnx_dir,
        "checkpoint_root": args.checkpoints,
        "warmup_iters": args.warmup,
        "timed_iters": args.timed,
    }

    if args.export:
        for path in export_targets(targets, args.onnx_dir, args.checkpoints):
            print(f"exported {path}")
    parity_path = args.out_dir / "parity.csv"
    if args.parity:
        parity = parity_table(targets, args.onnx_dir, args.checkpoints)
        write_table(parity, parity_path)
        print(parity[["model", "provider", "max_abs_err", "scaled_tolerance", "passed"]])
    if args.latency:
        jobs = build_jobs(
            targets, tuple(args.backend), torch_devices=tuple(args.torch_device), **common
        )
        latency = latency_sweep(jobs, pd.read_csv(parity_path), repeats=args.repeats)
        write_table(latency[latency["repeat"] == 1], args.out_dir / "latency.csv")
        if args.repeats > 1:
            write_table(stability_table(latency), args.out_dir / "stability.csv")
    if args.threads:
        jobs = build_jobs(
            targets, ("ort-cpu",), (1,), thread_counts=tuple(args.thread_counts), **common
        )
        table = latency_sweep(jobs, pd.read_csv(parity_path))
        write_table(table, args.out_dir / "threads.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
