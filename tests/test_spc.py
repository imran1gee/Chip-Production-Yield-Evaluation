"""Tests for quality screening, control limits, run rules, EWMA, and the Phase I/II screen.

These use synthetic data with known answers. They check the math and logic, not SECOM results.
"""

import numpy as np
import pandas as pd
import pytest

from semiyield.eda.quality import feature_columns, quality_report
from semiyield.spc.charts import ImrLimits, estimate_imr_limits, ewma_flags, western_electric_flags
from semiyield.spc.monitor import (
    baseline_cutoff,
    bh_qvalues,
    fail_association,
    fwer_pvalues,
    screen_features,
)


def test_imr_limits_recover_known_parameters() -> None:
    rng = np.random.default_rng(0)
    limits = estimate_imr_limits(rng.normal(10.0, 2.0, 5000))
    assert abs(limits.center - 10.0) < 0.1
    assert abs(limits.sigma - 2.0) < 0.1


def test_imr_limits_reject_constant_baseline() -> None:
    with pytest.raises(ValueError, match="sigma"):
        estimate_imr_limits(np.full(50, 3.0))


def test_imr_limits_reject_short_baseline() -> None:
    with pytest.raises(ValueError, match="at least"):
        estimate_imr_limits(np.arange(5, dtype=float))


def test_rule1_flags_single_far_point_only() -> None:
    limits = ImrLimits(center=0.0, sigma=1.0)
    x = np.zeros(20)
    x[10] = 3.5
    flags = western_electric_flags(x, limits)
    assert flags[10]
    assert flags.sum() == 1


def test_rule4_flags_eight_in_a_row_on_one_side() -> None:
    limits = ImrLimits(center=0.0, sigma=1.0)
    x = np.concatenate([np.zeros(3), np.full(8, 0.5)])  # indices 3 to 10 sit above center
    flags = western_electric_flags(x, limits)
    assert flags[10]
    assert not flags[6]


def test_ewma_flags_sustained_shift() -> None:
    limits = ImrLimits(center=0.0, sigma=1.0)
    x = np.full(60, 1.5)
    flags = ewma_flags(x, limits, lam=0.2, width_multiplier=3.0)
    assert flags[-1]
    assert not flags[0]


def test_bh_qvalues_match_hand_calculation() -> None:
    q = bh_qvalues(np.array([0.01, 0.04, 0.03]))
    assert np.allclose(q, [0.03, 0.04, 0.04])


def test_quality_report_flags_constant_and_sparse_features() -> None:
    data = pd.DataFrame(
        {
            "f000": [1.0, 2.0, 3.0, 4.0, 5.0],
            "f001": [7.0, 7.0, 7.0, 7.0, 7.0],
            "f002": [np.nan, np.nan, np.nan, 1.0, 2.0],
        }
    )
    assert feature_columns(data) == ["f000", "f001", "f002"]
    report = quality_report(data, max_missing=0.2).set_index("feature")
    assert report.loc["f000", "keep"]
    assert report.loc["f001", "drop_reason"] == "constant"
    assert report.loc["f002", "drop_reason"] == "too_much_missing"


def _synthetic(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    label = (rng.random(n) < 0.1).astype(int)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2008-07-19", periods=n, freq="h"),
            "label": label,
            "f000": rng.normal(0.0, 1.0, n) + 4.0 * label,  # real signal: shifted on fails
            "f001": rng.normal(0.0, 1.0, n),  # pure noise
        }
    )


def test_baseline_cutoff_uses_only_passing_lots() -> None:
    data = _synthetic()
    cutoff = baseline_cutoff(data, 0.5)
    passing = data.loc[data["label"] == 0, "timestamp"]
    assert cutoff in set(passing)


def test_association_ranks_true_signal_first_and_is_significant() -> None:
    data = _synthetic()
    result = screen_features(data, ["f000", "f001"], baseline_fraction=0.5)
    assoc = fail_association(result)
    assert assoc.iloc[0]["feature"] == "f000"
    assert assoc.set_index("feature").loc["f000", "n_fail"] == int(data["label"].sum())
    assert assoc.set_index("feature").loc["f000", "q_value"] < 0.05
    p_values = fwer_pvalues(result, assoc, n_perm=199, seed=1)
    assert p_values["f000"] < 0.05


def test_drifting_sensor_is_excluded_from_association() -> None:
    data = _synthetic()
    cutoff = baseline_cutoff(data, 0.5)
    late = data["timestamp"] > cutoff
    data.loc[late, "f001"] += 3.0  # the sensor moves for every lot after the baseline
    result = screen_features(data, ["f000", "f001"], baseline_fraction=0.5)
    summary = result.summary.set_index("feature")
    assert bool(summary.loc["f001", "drifting"])
    assert not bool(summary.loc["f000", "drifting"])
    assoc = fail_association(result)
    assert "f001" not in set(assoc["feature"])
