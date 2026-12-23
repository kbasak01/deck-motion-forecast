"""Compare the amplitude and period of MSS and corpus motion for the S175 hull at SS5."""

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from dmf.eval.tables import write_table
from dmf.mss.compare import (
    compare_against_corpus_spread,
    marginalize_over_speed,
    summarize_records,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mss/s175_ss5.yaml"))
    parser.add_argument("--mss-dir", type=Path, default=Path("artifacts/mss"))
    parser.add_argument("--corpus", type=Path, default=Path("artifacts/corpus"))
    parser.add_argument("--grid-kind", default="mss", choices=("mss", "corpus"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/transfer"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    fs = float(cfg["record"]["fs_hz"])

    rows = []
    for heading in map(float, cfg["headings_deg"]):
        for speed in map(float, cfg["speeds_kn"]):
            cell = f"h{heading:05.1f}_u{speed:04.1f}_s*"
            corpus = sorted((args.corpus / "s175").glob(f"SS5_{cell}.parquet"))
            mss = sorted((args.mss_dir / args.grid_kind).glob(f"S175_{cell}.csv"))
            c = summarize_records([pd.read_parquet(p) for p in corpus], fs, "corpus")
            m = summarize_records([pd.read_csv(p) for p in mss], fs, "mss")
            for metric in ("rms", "sig_amp", "tz_s"):
                table = compare_against_corpus_spread(c, m, metric)
                table.insert(0, "speed_kn", speed)
                table.insert(0, "heading_deg", heading)
                rows.append(table)

    summary = marginalize_over_speed(pd.concat(rows, ignore_index=True))
    print(f"wrote {write_table(summary, args.results_dir / 'generator_comparison.csv')}")
    print(summary[summary["metric"] == "rms"].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
