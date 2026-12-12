"""Phase I / Phase II screening of many sensors against a pass-only baseline.

Stages:

1. Screen (descriptive). Phase I limits come from passing lots in the first `baseline_fraction`
   of the time series. For every sensor we record the Western Electric and EWMA alarm rates on
   fails and passes. A sensor is DRIFTING when the median z-score of its passing lots sits more
   than `drift_shift_sd` sigma from the baseline center. Alarm rates on passes are diagnostics
   only: heavy tails and autocorrelation inflate them even without a shift.

2. Association (inferential). For non-drifting sensors, compare the z-scores of all fails and all
   passes, with z taken against the baseline limits (Mann-Whitney, two-sided). The AUC is the
   probability that a random fail scores above a random pass. The lots are also split into time
   blocks; a sensor is DIRECTION_STABLE when every block with enough fails points the same way as
   the full-period result. Benjamini-Hochberg controls false discoveries across sensors.
   Limitation: baseline passes help set the limits and also enter the test, which slightly
   favors the null.

3. Multiplicity. Circular shifts of the labels keep how fails cluster in time but break their
   link to each sensor. The maximum of |AUC - 0.5| over all tested sensors, across many shifts,
   gives a family-wise adjusted p-value.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata

from semiyield.spc.charts import (
    ImrLimits,
    estimate_imr_limits,
    ewma_flags,
    western_electric_flags,
)

MIN_OBSERVED_FRACTION = 0.8
MIN_BASELINE_POINTS = 20
MIN_GROUP_SIZE = 5
MIN_BLOCK_FAILS = 10
DRIFT_FALSE_ALARM_RATE = 0.05
DRIFT_SHIFT_SD = 1.0


@dataclass
class ScreenResult:
    """Output of `screen_features`.

    `z`, `we_flags` and `ewma_flags` cover the evaluation window (lots x kept features), with NaN
    where a lot was not measured. `z_all_lots` covers every lot, scaled by the baseline limits, and
    `all_labels` gives each lot's label. Column j corresponds to `columns[j]`.
    """

    cutoff: pd.Timestamp
    evaluation: pd.DataFrame
    columns: list[str]
    summary: pd.DataFrame
    z: np.ndarray
    z_all_lots: np.ndarray
    all_labels: np.ndarray
    we_flags: np.ndarray
    ewma_flags: np.ndarray
    limits: dict[str, ImrLimits] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)

    @property
    def drifting(self) -> set[str]:
        return set(self.summary.loc[self.summary["drifting"], "feature"].astype(str))


def baseline_cutoff(data: pd.DataFrame, baseline_fraction: float) -> pd.Timestamp:
    """Timestamp of the last passing lot inside the baseline window."""
    if not 0.0 < baseline_fraction < 1.0:
        raise ValueError("baseline_fraction must be between 0 and 1 (exclusive)")
    passing = data.loc[data["label"] == 0, "timestamp"].sort_values().reset_index(drop=True)
    index = int(len(passing) * baseline_fraction) - 1
    if index < 0:
        raise ValueError("Not enough passing lots to build a baseline")
    return pd.Timestamp(passing.iloc[index])


def _rates(flags: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature alarm rate on fails (detection) and on passes (false alarms).

    NaN entries in `flags` mean "not observed" and are excluded from both rates.
    """
    observed = ~np.isnan(flags)
    values = np.where(observed, flags, 0.0)
    is_fail = (np.asarray(labels) == 1)[:, None]
    is_pass = ~is_fail
    n_fail = (observed & is_fail).sum(axis=0)
    n_pass = (observed & is_pass).sum(axis=0)
    detection = np.where(n_fail > 0, (values * is_fail).sum(axis=0) / np.maximum(n_fail, 1), np.nan)
    false_alarm = np.where(
        n_pass > 0, (values * is_pass).sum(axis=0) / np.maximum(n_pass, 1), np.nan
    )
    return detection, false_alarm


def _auc(values: np.ndarray, labels: np.ndarray) -> float:
    """Probability that a random fail scores above a random pass (ties count one half)."""
    observed = ~np.isnan(values)
    v = values[observed]
    is_fail = np.asarray(labels)[observed] == 1
    n_fail = int(is_fail.sum())
    n_pass = int((~is_fail).sum())
    if n_fail == 0 or n_pass == 0:
        return float("nan")
    ranks = rankdata(v)
    u = ranks[is_fail].sum() - n_fail * (n_fail + 1) / 2.0
    return float(u / (n_fail * n_pass))


def bh_qvalues(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), in the original order."""
    p = np.asarray(p_values, dtype=float)
    n = p.size
    if n == 0:
        return p.copy()
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(ranked, 1.0)
    return q


def screen_features(
    data: pd.DataFrame,
    features: list[str],
    baseline_fraction: float = 0.5,
    min_observed: float = MIN_OBSERVED_FRACTION,
    ewma_lambda: float = 0.2,
    ewma_width: float = 3.0,
    drift_false_alarm_rate: float = DRIFT_FALSE_ALARM_RATE,
    drift_shift_sd: float = DRIFT_SHIFT_SD,
) -> ScreenResult:
    """Set limits per sensor on the baseline, then screen every sensor on the evaluation window."""
    cutoff = baseline_cutoff(data, baseline_fraction)
    is_baseline = (data["label"] == 0) & (data["timestamp"] <= cutoff)
    evaluation = data.loc[data["timestamp"] > cutoff].reset_index(drop=True)
    labels = evaluation["label"].to_numpy()
    baseline_frame = data.loc[is_baseline]

    n_eval = len(evaluation)
    z_eval_all = np.full((n_eval, len(features)), np.nan)
    we = np.full((n_eval, len(features)), np.nan)
    ew = np.full((n_eval, len(features)), np.nan)
    limits: dict[str, ImrLimits] = {}
    skipped: dict[str, str] = {}

    for j, col in enumerate(features):
        base_vals = baseline_frame[col].to_numpy(dtype=float)
        base_vals = base_vals[~np.isnan(base_vals)]
        eval_vals = evaluation[col].to_numpy(dtype=float)
        observed = ~np.isnan(eval_vals)

        if base_vals.size < MIN_BASELINE_POINTS:
            skipped[col] = "too few baseline values"
            continue
        if observed.mean() < min_observed:
            skipped[col] = f"only {observed.mean():.0%} observed in evaluation window"
            continue
        try:
            limit = estimate_imr_limits(base_vals)
        except ValueError as exc:
            skipped[col] = str(exc)
            continue

        values = eval_vals[observed]
        z_eval_all[observed, j] = (values - limit.center) / limit.sigma
        we[observed, j] = western_electric_flags(values, limit)
        ew[observed, j] = ewma_flags(values, limit, lam=ewma_lambda, width_multiplier=ewma_width)
        limits[col] = limit

    kept_idx = [j for j, col in enumerate(features) if col in limits]
    kept = [features[j] for j in kept_idx]
    z_kept = z_eval_all[:, kept_idx]
    we_kept = we[:, kept_idx]
    ew_kept = ew[:, kept_idx]

    all_labels = data["label"].to_numpy()
    z_all_lots = np.full((len(data), len(kept)), np.nan)
    for k, col in enumerate(kept):
        lim = limits[col]
        z_all_lots[:, k] = (data[col].to_numpy(dtype=float) - lim.center) / lim.sigma

    detection, false_alarm = _rates(we_kept, labels)
    ew_detection, ew_false_alarm = _rates(ew_kept, labels)
    fail_observed = (~np.isnan(we_kept) & (labels == 1)[:, None]).sum(axis=0)

    pass_shift_sd = np.array(
        [
            float(np.median(z_kept[(labels == 0) & ~np.isnan(z_kept[:, k]), k]))
            if np.any((labels == 0) & ~np.isnan(z_kept[:, k]))
            else np.nan
            for k in range(z_kept.shape[1])
        ],
        dtype=float,
    )
    high_pass_alarm_rate = false_alarm > drift_false_alarm_rate
    drifting = np.abs(pass_shift_sd) > drift_shift_sd

    summary = pd.DataFrame(
        {
            "feature": kept,
            "n_observed": (~np.isnan(we_kept)).sum(axis=0),
            "n_fail_observed": fail_observed,
            "detection_rate": detection,
            "false_alarm_rate": false_alarm,
            "ewma_detection_rate": ew_detection,
            "ewma_false_alarm_rate": ew_false_alarm,
            "pass_median_shift_sd": pass_shift_sd,
            "high_pass_alarm_rate": high_pass_alarm_rate,
            "drifting": drifting,
        }
    )

    return ScreenResult(
        cutoff=cutoff,
        evaluation=evaluation,
        columns=kept,
        summary=summary,
        z=z_kept,
        z_all_lots=z_all_lots,
        all_labels=all_labels,
        we_flags=we_kept,
        ewma_flags=ew_kept,
        limits=limits,
        skipped=skipped,
    )


ASSOCIATION_COLUMNS = [
    "feature",
    "n_fail",
    "n_pass",
    "auc",
    "p_value",
    "q_value",
    "block_aucs",
    "block_fails",
    "direction_stable",
]


def fail_association(
    result: ScreenResult,
    n_blocks: int = 3,
    min_block_fails: int = MIN_BLOCK_FAILS,
) -> pd.DataFrame:
    """Fail-versus-pass test per non-drifting sensor, with BH q-values and time-block stability."""
    labels = result.all_labels
    drifting = result.drifting
    blocks = np.array_split(np.arange(labels.size), n_blocks)
    rows: list[dict[str, object]] = []
    for j, feature in enumerate(result.columns):
        if feature in drifting:
            continue
        z = result.z_all_lots[:, j]
        observed = ~np.isnan(z)
        fails = z[observed & (labels == 1)]
        passes = z[observed & (labels == 0)]
        if fails.size < MIN_GROUP_SIZE or passes.size < MIN_GROUP_SIZE:
            continue
        test = mannwhitneyu(fails, passes, alternative="two-sided")
        auc = float(test.statistic) / (fails.size * passes.size)

        block_aucs: list[float] = []
        block_fails: list[int] = []
        for idx in blocks:
            zb = z[idx]
            lb = labels[idx]
            block_fails.append(int(np.sum((lb == 1) & ~np.isnan(zb))))
            block_aucs.append(_auc(zb, lb))

        direction = np.sign(auc - 0.5)
        checked = [
            a
            for a, nf in zip(block_aucs, block_fails, strict=True)
            if nf >= min_block_fails and np.isfinite(a)
        ]
        stable = len(checked) == n_blocks and all(np.sign(a - 0.5) == direction for a in checked)

        rows.append(
            {
                "feature": feature,
                "n_fail": int(fails.size),
                "n_pass": int(passes.size),
                "auc": auc,
                "p_value": float(test.pvalue),
                "block_aucs": ";".join(f"{a:.3f}" for a in block_aucs),
                "block_fails": ";".join(str(f) for f in block_fails),
                "direction_stable": bool(stable),
            }
        )
    if not rows:
        return pd.DataFrame(columns=ASSOCIATION_COLUMNS)
    table = pd.DataFrame(rows)
    table["q_value"] = bh_qvalues(table["p_value"].to_numpy())
    table = table[ASSOCIATION_COLUMNS]
    return table.sort_values("p_value", ignore_index=True)


def fwer_pvalues(
    result: ScreenResult,
    association: pd.DataFrame,
    n_perm: int = 500,
    seed: int = 42,
) -> pd.Series:
    """Family-wise adjusted p-values from circular shifts of the labels.

    Each shift keeps the fail count and the clustering of fails in time. The null statistic
    is the largest |AUC - 0.5| across the tested sensors.
    """
    if n_perm < 1:
        raise ValueError("n_perm must be at least 1")
    if association.empty:
        return pd.Series(dtype=float, name="p_fwer")

    labels = result.all_labels
    n = labels.size
    tested = association["feature"].astype(str).tolist()
    cols = [result.columns.index(f) for f in tested]
    z = result.z_all_lots[:, cols]
    observed = np.array([abs(_auc(z[:, k], labels) - 0.5) for k in range(len(cols))])

    rng = np.random.default_rng(seed)
    null_max = np.full(n_perm, np.nan)
    for b in range(n_perm):
        shifted = np.roll(labels, int(rng.integers(1, n)))
        stats = np.array([abs(_auc(z[:, k], shifted) - 0.5) for k in range(len(cols))])
        if np.isfinite(stats).any():
            null_max[b] = np.nanmax(stats)

    p_values: dict[str, float] = {}
    for feature, stat in zip(tested, observed, strict=True):
        if not np.isfinite(stat):
            p_values[feature] = float("nan")
            continue
        exceed = int(np.sum(null_max >= stat))
        p_values[feature] = (1 + exceed) / (n_perm + 1)
    return pd.Series(p_values, name="p_fwer", dtype=float)
