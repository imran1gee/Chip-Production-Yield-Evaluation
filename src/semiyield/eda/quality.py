"""Data-quality screen for wide feature frames such as SECOM.

Each feature gets a row with its missingness, cardinality, spread, and a half-split shift
(mean change between the first and second half of the time series, in units of the overall std).
Features that are constant or too sparse are marked with a drop reason and keep=False.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_PREFIX = "f"


def feature_columns(data: pd.DataFrame) -> list[str]:
    """Return columns named f000, f001, ... in their original order."""
    return [c for c in data.columns if c.startswith(FEATURE_PREFIX) and c[1:].isdigit()]


def quality_report(data: pd.DataFrame, max_missing: float = 0.2) -> pd.DataFrame:
    """One row per feature with quality metrics, a drop reason, and a keep flag."""
    if not 0.0 <= max_missing <= 1.0:
        raise ValueError("max_missing must be between 0 and 1")

    cols = feature_columns(data)
    x = data[cols].astype(float)
    half = len(x) // 2
    first_mean = x.iloc[:half].mean().to_numpy()
    second_mean = x.iloc[half:].mean().to_numpy()
    std = x.std(ddof=1).to_numpy()
    safe_std = np.where(std > 0, std, 1.0)
    half_shift = np.where(std > 0, (second_mean - first_mean) / safe_std, np.nan)

    report = pd.DataFrame(
        {
            "feature": cols,
            "pct_missing": x.isna().mean().to_numpy(),
            "n_unique": x.nunique(dropna=True).to_numpy(),
            "std": std,
            "half_shift_sd": half_shift,
        }
    )
    report["drop_reason"] = np.select(
        [report["n_unique"] <= 1, report["pct_missing"] > max_missing],
        ["constant", "too_much_missing"],
        default="",
    )
    report["keep"] = report["drop_reason"] == ""
    return report
