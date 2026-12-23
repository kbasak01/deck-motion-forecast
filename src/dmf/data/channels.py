"""Corpus channel names and the `ideal` <-> `imu` correspondence between them."""

from dmf.sim.imu import IDEAL_COLUMNS, IMU_COLUMNS

__all__ = [
    "IMU_BY_IDEAL",
]

# Logical channel name -> `imu` corpus column, for the six channels that have a noisy twin.
IMU_BY_IDEAL: dict[str, str] = dict(zip(IDEAL_COLUMNS[:6], IMU_COLUMNS, strict=True))
