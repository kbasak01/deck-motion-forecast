"""Generate S175 deck motion from the MSS strip-theory RAOs, one CSV per realization."""

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from dmf.mss.export import generate_all


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mss/s175_ss5.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/mss"), help="records")
    parser.add_argument("--results-dir", type=Path, default=Path("results/transfer"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    manifest_path = generate_all(cfg, args.out_dir)
    manifest = pd.read_csv(manifest_path)
    print(f"[mss] wrote {len(manifest)} records -> {manifest_path}")

    # Compare the mean over realizations: one 600 s record scatters by about 3.5% in Hs.
    for label, column, tolerance in (
        ("Hs", "hs_rel_err", cfg["match_tolerance"]["hs_rel"]),
        ("Tz", "tz_rel_err", cfg["match_tolerance"]["tz_rel"]),
    ):
        mean = float(manifest[column].mean())
        status = "ok" if abs(mean) <= float(tolerance) else "OUT OF TOLERANCE"
        print(f"[mss] {label} relative error {mean:+.4f} (tolerance {tolerance}): {status}")

    match = manifest.groupby("grid_kind")[
        ["hs_target_m", "hs_realized_m", "hs_rel_err", "tz_target_s", "tz_realized_s", "tz_rel_err"]
    ].agg(["mean", "std", "count"])
    match.columns = ["_".join(c) for c in match.columns]
    args.results_dir.mkdir(parents=True, exist_ok=True)
    match.reset_index().to_csv(args.results_dir / "spectrum_match.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
