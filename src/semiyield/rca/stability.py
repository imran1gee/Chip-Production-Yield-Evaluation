"""Phase 4: root-cause stability checks for SECOM.

- Fold stability: top-k sensors by univariate F-score in each CV fold, pairwise Jaccard.
- Label-shuffle placebo: the same top-k procedure on permuted labels, to show the overlap an
  unrelated signal would produce.
- Correlation grouping: sensors with |r| > threshold are merged into groups, so one physical
  cause is not counted as many separate sensors.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold


def top_k(X: np.ndarray, y: np.ndarray, k: int) -> set[int]:
    f, _ = f_classif(X, y)
    f = np.nan_to_num(f, nan=0.0)
    return set(np.argsort(-f)[:k].tolist())


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def fold_stability(X: np.ndarray, y: np.ndarray, k: int = 20, seed: int = 42) -> dict[str, float]:
    X = SimpleImputer(strategy="median").fit_transform(X)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    sets = [top_k(X[tr], y[tr], k) for tr, _ in skf.split(X, y)]
    pairs = [jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    # Placebo: same procedure, labels permuted.
    rng = np.random.default_rng(seed)
    placebo_pairs = []
    for _ in range(20):
        yp = rng.permutation(y)
        ps = [top_k(X[tr], yp[tr], k) for tr, _ in skf.split(X, yp)]
        placebo_pairs += [jaccard(ps[i], ps[j]) for i in range(len(ps)) for j in range(i + 1, len(ps))]
    return {
        "k": k,
        "mean_jaccard_real": float(np.mean(pairs)),
        "mean_jaccard_placebo": float(np.mean(placebo_pairs)),
        "n_folds": len(sets),
    }


def correlation_groups(X: np.ndarray, threshold: float = 0.9) -> list[list[int]]:
    """Connected components of the |r| > threshold graph (single-linkage grouping)."""
    Xf = SimpleImputer(strategy="median").fit_transform(X)
    keep = np.std(Xf, axis=0) > 0
    idx = np.where(keep)[0]
    corr = np.abs(np.corrcoef(Xf[:, idx], rowvar=False))
    n = len(idx)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            if corr[i, j] > threshold:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(int(idx[i]))
    return sorted(groups.values(), key=len, reverse=True)
