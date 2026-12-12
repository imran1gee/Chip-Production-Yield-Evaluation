"""Phase 2: multivariate monitoring with PCA (Hotelling T² and Q-residual).

Inputs are baseline-standardized sensor values (z-scores against the Phase I limits from
`screen_features`). Missing values are set to 0 (the baseline center). The model is fit on
baseline passing lots only. The number of components is chosen by parallel analysis.
Control limits are empirical percentiles of T² and Q on baseline passing lots, so they do not
assume Gaussian data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class PcaMonitor:
    n_components: int
    pca: PCA
    t2_limit: float
    q_limit: float
    alpha: float

    def scores(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (T², Q) for rows of standardized data."""
        x = np.nan_to_num(z, nan=0.0)
        t = self.pca.transform(x)
        t2 = np.sum(t**2 / self.pca.explained_variance_, axis=1)
        recon = self.pca.inverse_transform(t)
        q = np.sum((x - recon) ** 2, axis=1)
        return t2, q


def parallel_analysis(
    z: np.ndarray, n_sims: int = 100, quantile: float = 0.95, seed: int = 42
) -> int:
    """Number of components whose eigenvalue exceeds the random-data reference (Horn's method)."""
    x = np.nan_to_num(z, nan=0.0)
    n, p = x.shape
    observed = np.linalg.eigvalsh(np.corrcoef(x, rowvar=False))[::-1]
    rng = np.random.default_rng(seed)
    sims = np.empty((n_sims, p))
    for s in range(n_sims):
        noise = rng.standard_normal((n, p))
        sims[s] = np.linalg.eigvalsh(np.corrcoef(noise, rowvar=False))[::-1]
    reference = np.quantile(sims, quantile, axis=0)
    above = observed > reference
    if not above.any():
        return 1
    # Count the leading run of eigenvalues above the reference.
    k = int(np.argmin(above)) if not above.all() else p
    return max(1, k)


def fit_monitor(
    z_baseline_pass: np.ndarray,
    n_components: int | None = None,
    alpha: float = 0.01,
    seed: int = 42,
) -> PcaMonitor:
    """Fit PCA on baseline passing lots and set empirical T² and Q limits."""
    x = np.nan_to_num(z_baseline_pass, nan=0.0)
    k = n_components or parallel_analysis(x, seed=seed)
    pca = PCA(n_components=k, random_state=seed).fit(x)
    monitor = PcaMonitor(n_components=k, pca=pca, t2_limit=np.nan, q_limit=np.nan, alpha=alpha)
    t2, q = monitor.scores(z_baseline_pass)
    return PcaMonitor(
        n_components=k,
        pca=pca,
        t2_limit=float(np.quantile(t2, 1 - alpha)),
        q_limit=float(np.quantile(q, 1 - alpha)),
        alpha=alpha,
    )


def evaluate(monitor: PcaMonitor, z_eval: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """AUC of T² and Q for fails vs passes, plus alarm rates on passes and fails."""
    t2, q = monitor.scores(z_eval)
    fail = labels == 1
    out: dict[str, float] = {}
    if fail.any() and (~fail).any():
        out["auc_t2"] = float(roc_auc_score(fail, t2))
        out["auc_q"] = float(roc_auc_score(fail, q))
    out["alarm_rate_t2_pass"] = float(np.mean(t2[~fail] > monitor.t2_limit))
    out["alarm_rate_q_pass"] = float(np.mean(q[~fail] > monitor.q_limit))
    if fail.any():
        out["alarm_rate_t2_fail"] = float(np.mean(t2[fail] > monitor.t2_limit))
        out["alarm_rate_q_fail"] = float(np.mean(q[fail] > monitor.q_limit))
    out["n_components"] = float(monitor.n_components)
    return out
