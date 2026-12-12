"""One-time conversion of LSWMD.pkl to a plain pickle of lists and numpy arrays.

Run this in an environment with an OLD pandas (1.x), which can read the 2019 file:
    python -m semiyield.wafer.convert --src data/raw/wm811k/LSWMD.pkl --dst data/raw/wm811k/labeled_wafers.pkl

The output holds no pandas objects, so the main pipeline can read it with any pandas version.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def _first_label(value: object) -> str | None:
    arr = np.asarray(value, dtype=object)
    if arr.size == 0:
        return None
    text = str(arr.ravel()[0]).strip()
    if not text:
        return None
    return "None" if text.lower() == "none" else text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert LSWMD.pkl to a plain labeled-wafer pickle.")
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    args = parser.parse_args(argv)

    raw = pd.read_pickle(args.src)
    maps: list[np.ndarray] = []
    lots: list[str] = []
    labels: list[str] = []
    for wafer, lot, failure in zip(raw["waferMap"], raw["lotName"], raw["failureType"], strict=True):
        label = _first_label(failure)
        if label is None:
            continue
        maps.append(np.asarray(wafer, dtype=np.int8))
        lots.append(str(np.asarray(lot, dtype=object).ravel()[0]) if np.size(lot) else "")
        labels.append(label)

    payload = {"waferMap": maps, "lotName": lots, "label": labels}
    with args.dst.open("wb") as fh:
        pickle.dump(payload, fh, protocol=4)
    print(f"Wrote {len(labels)} labeled wafers to {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
