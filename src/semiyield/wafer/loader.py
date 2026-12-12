"""Load labeled WM-811K wafers.

Accepts either:
- the converted file from `semiyield.wafer.convert` (plain dict of lists), or
- the original LSWMD.pkl, if it loads with the installed pandas.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def _label(value: object) -> str | None:
    inner: object = value
    for _ in range(3):
        if isinstance(inner, (list, tuple, np.ndarray)):
            if len(inner) == 0:
                return None
            inner = inner[0]
        else:
            break
    if not isinstance(inner, str) or not inner.strip():
        return None
    name = inner.strip()
    return "None" if name.lower() == "none" else name


def load_labeled_wafers(path: Path) -> pd.DataFrame:
    """Return labeled wafers with columns waferMap, lotName, label."""
    with path.open("rb") as fh:
        try:
            obj = pickle.load(fh)  # noqa: S301 - trusted local file
        except Exception:
            obj = None
    if isinstance(obj, dict) and {"waferMap", "lotName", "label"} <= obj.keys():
        return pd.DataFrame(
            {
                "waferMap": list(obj["waferMap"]),
                "lotName": [str(x) for x in obj["lotName"]],
                "label": list(obj["label"]),
            }
        )
    raw = pd.read_pickle(path)
    out = pd.DataFrame(
        {
            "waferMap": raw["waferMap"].to_numpy(),
            "lotName": raw["lotName"].astype(str).to_numpy(),
            "label": [_label(v) for v in raw["failureType"].to_numpy()],
        }
    )
    return out.dropna(subset=["label"]).reset_index(drop=True)
