"""Individuals (I) control limits, Western Electric run rules, and EWMA.

Conventions:
- Inputs are one feature in time order with no NaN values.
- Rules 2 to 4 look at a sliding window and flag the most recent point in that window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

# d2 for moving ranges of span 2. Dividing the average moving range by this gives sigma.
D2_SPAN2 = 1.128
MIN_BASELINE = 20

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class ImrLimits:
    """Center line and 3-sigma limits estimated from in-control data."""

    center: float
    sigma: float

    @property
    def ucl(self) -> float:
        return self.center + 3.0 * self.sigma

    @property
    def lcl(self) -> float:
        return self.center - 3.0 * self.sigma


def estimate_imr_limits(baseline: FloatArray) -> ImrLimits:
    """Estimate limits from baseline values using the average moving range."""
    values = np.asarray(baseline, dtype=float)
    values = values[~np.isnan(values)]
    if values.size < MIN_BASELINE:
        raise ValueError(f"Need at least {MIN_BASELINE} baseline values, got {values.size}")
    sigma = float(np.mean(np.abs(np.diff(values))) / D2_SPAN2)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Baseline sigma is zero or undefined")
    return ImrLimits(center=float(values.mean()), sigma=sigma)


def western_electric_flags(values: FloatArray, limits: ImrLimits) -> BoolArray:
    """Flag points that violate Western Electric rules 1 to 4."""
    z = (np.asarray(values, dtype=float) - limits.center) / limits.sigma
    flags = np.zeros(z.size, dtype=bool)

    # Rule 1: one point beyond 3 sigma.
    flags |= np.abs(z) > 3.0

    # Rule 2: two of three consecutive points beyond 2 sigma on the same side.
    if z.size >= 3:
        windows = sliding_window_view(z, 3)
        hit = ((windows > 2.0).sum(axis=1) >= 2) | ((windows < -2.0).sum(axis=1) >= 2)
        flags[2:] |= hit

    # Rule 3: four of five consecutive points beyond 1 sigma on the same side.
    if z.size >= 5:
        windows = sliding_window_view(z, 5)
        hit = ((windows > 1.0).sum(axis=1) >= 4) | ((windows < -1.0).sum(axis=1) >= 4)
        flags[4:] |= hit

    # Rule 4: eight consecutive points on the same side of the center line.
    if z.size >= 8:
        windows = sliding_window_view(z, 8)
        hit = np.all(windows > 0.0, axis=1) | np.all(windows < 0.0, axis=1)
        flags[7:] |= hit

    return flags


def ewma_flags(
    values: FloatArray,
    limits: ImrLimits,
    lam: float = 0.2,
    width_multiplier: float = 3.0,
) -> BoolArray:
    """Flag points where the exponentially weighted moving average leaves its control limits.

    Uses the time-varying limits, so early points get narrower limits than steady state.
    """
    if not 0.0 < lam <= 1.0:
        raise ValueError("lam must be in (0, 1]")
    x = np.asarray(values, dtype=float)
    flags = np.zeros(x.size, dtype=bool)
    smoothed = limits.center
    for t, value in enumerate(x, start=1):
        smoothed = lam * value + (1.0 - lam) * smoothed
        spread = (lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * t))
        half_width = width_multiplier * limits.sigma * np.sqrt(spread)
        flags[t - 1] = abs(smoothed - limits.center) > half_width
    return flags
