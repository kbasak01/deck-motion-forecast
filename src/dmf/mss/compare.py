"""Statistical comparison of MSS trajectories against the corpus."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd

from dmf.typedefs import FloatArray

# DOFs compared.
COMPARE_DOFS: Final[tuple[str, ...]] = ("roll", "pitch", "heave")


@dataclass(frozen=True)
class ChannelStats:
    """Summary statistics for one channel of one record."""

    rms: float
    tz_s: float
    sig_amp: float


def zero_crossing_period(signal: FloatArray, fs_hz: float) -> float:
    """Mean period between successive upward zero crossings, seconds."""
    x = np.asarray(signal, dtype=np.float64)
    x = x - x.mean()
    neg = np.signbit(x)
    idx = np.where((~neg[1:]) & neg[:-1])[0]
    if idx.size < 2:
        return float("nan")
    return float(np.mean(np.diff(idx)) / fs_hz)


def channel_stats(signal: FloatArray, fs_hz: float) -> ChannelStats:
    """Compute RMS, significant single amplitude and zero-crossing period."""
    x = np.asarray(signal, dtype=np.float64)
    rms = float(np.sqrt(np.mean((x - x.mean()) ** 2)))
    return ChannelStats(rms=rms, tz_s=zero_crossing_period(x, fs_hz), sig_amp=2.0 * rms)


def summarize_records(frames: list[pd.DataFrame], fs_hz: float, source: str) -> pd.DataFrame:
    """Summarise a set of records, one row per (record, dof)."""
    rows: list[dict[str, object]] = []
    for i, frame in enumerate(frames):
        for dof in COMPARE_DOFS:
            st = channel_stats(frame[dof].to_numpy(), fs_hz)
            rows.append(
                {
                    "source": source,
                    "record": i,
                    "dof": dof,
                    "rms": st.rms,
                    "sig_amp": st.sig_amp,
                    "tz_s": st.tz_s,
                }
            )
    return pd.DataFrame(rows)


def marginalize_over_speed(stats: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-(heading, speed) rows to one row per (heading, DOF), correctly."""
    rows: list[dict[str, object]] = []
    for (heading, metric, dof), group in stats.groupby(["heading_deg", "metric", "dof"]):
        corpus_mean = float(group["corpus_mean"].mean())
        corpus_sd = float(group["corpus_sd"].mean())
        mss_mean = float(group["mss_mean"].mean())
        per_speed = group["ratio_mss_over_corpus"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "heading_deg": heading,
                "metric": metric,
                "dof": dof,
                "corpus_mean": corpus_mean,
                "corpus_sd": corpus_sd,
                "mss_mean": mss_mean,
                "ratio_mss_over_corpus": mss_mean / corpus_mean if corpus_mean else float("nan"),
                "z_in_corpus_sd": (
                    (mss_mean - corpus_mean) / corpus_sd if corpus_sd else float("nan")
                ),
                "ratio_min_over_speed": float(np.nanmin(per_speed)),
                "ratio_max_over_speed": float(np.nanmax(per_speed)),
                "ratio_spread_over_speed": float(np.nanmax(per_speed) - np.nanmin(per_speed)),
                "n_speeds": int(len(group)),
            }
        )
    return pd.DataFrame(rows)


def compare_against_corpus_spread(
    corpus: pd.DataFrame, mss: pd.DataFrame, metric: str
) -> pd.DataFrame:
    """Express the MSS value in units of the corpus's own across-seed spread."""
    rows: list[dict[str, object]] = []
    for dof in COMPARE_DOFS:
        c = corpus.loc[corpus["dof"] == dof, metric].to_numpy(dtype=np.float64)
        m = mss.loc[mss["dof"] == dof, metric].to_numpy(dtype=np.float64)
        c_mean, c_sd = float(np.mean(c)), float(np.std(c, ddof=1))
        m_mean, m_sd = float(np.mean(m)), float(np.std(m, ddof=1))
        rows.append(
            {
                "dof": dof,
                "metric": metric,
                "corpus_mean": c_mean,
                "corpus_sd": c_sd,
                "corpus_n": int(c.size),
                "mss_mean": m_mean,
                "mss_sd": m_sd,
                "mss_n": int(m.size),
                "ratio_mss_over_corpus": m_mean / c_mean if c_mean else float("nan"),
                "z_in_corpus_sd": (m_mean - c_mean) / c_sd if c_sd else float("nan"),
            }
        )
    return pd.DataFrame(rows)
