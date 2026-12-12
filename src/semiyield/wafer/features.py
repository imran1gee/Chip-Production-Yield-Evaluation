"""Phase 5: geometric features for WM-811K wafer maps.

A wafer map is a 2D array with values 0 (outside wafer), 1 (good die), 2 (defective die).
Features: failing-die density in radial rings, angular sectors, a center blob, an edge ring,
and row/column projections. Each feature is a fraction of the valid die in its region.
"""

from __future__ import annotations

import numpy as np

N_RINGS = 6
N_SECTORS = 8


def wafer_features(wafer: np.ndarray) -> np.ndarray:
    w = np.asarray(wafer)
    h, wd = w.shape
    yy, xx = np.mgrid[0:h, 0:wd]
    cy, cx = (h - 1) / 2.0, (wd - 1) / 2.0
    on = w > 0
    fail = w == 2
    r = np.hypot(yy - cy, xx - cx)
    r_norm = r / max(r.max(), 1e-9)
    theta = np.arctan2(yy - cy, xx - cx)
    sector = ((theta + np.pi) / (2 * np.pi) * N_SECTORS).astype(int) % N_SECTORS

    def frac(mask: np.ndarray) -> float:
        n = int((mask & on).sum())
        return float((mask & fail).sum() / n) if n else 0.0

    feats: list[float] = []
    ring_edges = np.linspace(0, 1, N_RINGS + 1)
    for a, b in zip(ring_edges[:-1], ring_edges[1:], strict=True):
        feats.append(frac((r_norm >= a) & (r_norm < b + (1e-9 if b == 1 else 0))))
    for s in range(N_SECTORS):
        feats.append(frac(sector == s))
    feats.append(frac(r_norm < 0.3))  # center
    feats.append(frac(r_norm > 0.85))  # edge ring
    n_on_rows = np.bincount(yy[on], minlength=h).astype(float)
    n_fail_rows = np.bincount(yy[fail], minlength=h).astype(float)
    n_on_cols = np.bincount(xx[on], minlength=wd).astype(float)
    n_fail_cols = np.bincount(xx[fail], minlength=wd).astype(float)
    row_frac = np.divide(n_fail_rows, n_on_rows, out=np.zeros(h), where=n_on_rows > 0)
    col_frac = np.divide(n_fail_cols, n_on_cols, out=np.zeros(wd), where=n_on_cols > 0)
    feats.append(float(np.std(row_frac)))
    feats.append(float(np.std(col_frac)))
    feats.append(float(fail.sum() / max(on.sum(), 1)))  # overall fail density
    return np.asarray(feats, dtype=float)
