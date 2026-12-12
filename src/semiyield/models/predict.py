"""Phase 3: leakage-free fail prediction on SECOM.

All preprocessing (imputation, variance filter, feature selection, scaling) lives inside a
sklearn Pipeline, so it is refit within each training fold. Evaluation uses repeated stratified
CV and a time holdout (last 30% of lots, the most recent production).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import RepeatedStratifiedKFold


def build_pipeline(model: str, k: int = 50, seed: int = 42) -> Pipeline:
    if model == "logreg":
        est = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
    elif model == "hgb":
        est = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced", random_state=seed
        )
    else:
        raise ValueError(model)
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold(0.0)),
            ("select", SelectKBest(f_classif, k=k)),
            ("scale", StandardScaler()),
            ("clf", CalibratedClassifierCV(est, method="sigmoid", cv=3)),
        ]
    )


def bootstrap_ci(y: np.ndarray, p: np.ndarray, metric, n: int = 500, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(metric(y[idx], p[idx]))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def cv_scores(X: np.ndarray, y: np.ndarray, model: str, seed: int = 42) -> pd.DataFrame:
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed)
    rows = []
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        pipe = build_pipeline(model, seed=seed).fit(X[tr], y[tr])
        p = pipe.predict_proba(X[te])[:, 1]
        rows.append(
            {
                "model": model,
                "split": i,
                "roc_auc": roc_auc_score(y[te], p),
                "pr_auc": average_precision_score(y[te], p),
                "brier": brier_score_loss(y[te], p),
            }
        )
    return pd.DataFrame(rows)


def time_holdout(X: np.ndarray, y: np.ndarray, model: str, frac: float = 0.7, seed: int = 42) -> dict[str, float]:
    cut = int(len(y) * frac)
    pipe = build_pipeline(model, seed=seed).fit(X[:cut], y[:cut])
    p = pipe.predict_proba(X[cut:])[:, 1]
    yt = y[cut:]
    lo, hi = bootstrap_ci(yt, p, roc_auc_score, seed=seed)
    plo, phi = bootstrap_ci(yt, p, average_precision_score, seed=seed)
    return {
        "model": model,
        "n_test": int(len(yt)),
        "n_fail_test": int(yt.sum()),
        "roc_auc": float(roc_auc_score(yt, p)),
        "roc_auc_ci_low": lo,
        "roc_auc_ci_high": hi,
        "pr_auc": float(average_precision_score(yt, p)),
        "pr_auc_ci_low": plo,
        "pr_auc_ci_high": phi,
        "brier": float(brier_score_loss(yt, p)),
    }


def cost_threshold(y: np.ndarray, p: np.ndarray, cost_fn: float = 10.0, cost_fp: float = 1.0) -> dict[str, float]:
    """Choose the threshold that minimizes illustrative cost: cost_fn per missed fail, cost_fp per false alarm."""
    best = (np.inf, 0.5)
    for t in np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99))):
        pred = p >= t
        fn = np.sum((~pred) & (y == 1))
        fp = np.sum(pred & (y == 0))
        cost = cost_fn * fn + cost_fp * fp
        if cost < best[0]:
            best = (cost, float(t))
    t = best[1]
    pred = p >= t
    return {
        "threshold": t,
        "total_cost": float(best[0]),
        "recall": float(np.sum(pred & (y == 1)) / max(1, np.sum(y == 1))),
        "precision": float(np.sum(pred & (y == 1)) / max(1, np.sum(pred))),
        "cost_fn": cost_fn,
        "cost_fp": cost_fp,
    }
