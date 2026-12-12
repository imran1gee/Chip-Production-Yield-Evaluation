"""Loader and contract checks for the UCI SECOM semiconductor dataset.

Raw files (inside secom.zip):
    secom.data         whitespace-separated, one lot per row, 590 sensor/test columns, "NaN" = missing
    secom_labels.data  one line per lot: "<label> <timestamp>", label -1 = pass, 1 = fail

Output convention: `label` is 1 for fail and 0 for pass, which matches the usual positive class.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FEATURES_FILE = "secom.data"
LABELS_FILE = "secom_labels.data"
TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M:%S"


def read_labels(path: Path) -> pd.DataFrame:
    """Parse the label file into a frame with `timestamp` and `label` columns."""
    labels: list[int] = []
    timestamps: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"{path.name} line {line_no}: expected '<label> <timestamp>'")
            label_text, timestamp_text = parts
            if label_text not in {"-1", "1"}:
                raise ValueError(f"{path.name} line {line_no}: unexpected label {label_text!r}")
            labels.append(int(label_text))
            timestamps.append(timestamp_text.strip().strip('"'))

    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(timestamps, format=TIMESTAMP_FORMAT),
            "label": [1 if value == 1 else 0 for value in labels],
        }
    )
    return frame


def read_features(path: Path, n_features: int) -> pd.DataFrame:
    """Parse the feature matrix. Column names are f000..f589 so they are stable and sortable."""
    frame = pd.read_csv(path, sep=r"\s+", header=None, na_values=["NaN"])
    if frame.shape[1] != n_features:
        raise ValueError(f"{path.name}: expected {n_features} columns, found {frame.shape[1]}")
    frame.columns = [f"f{i:03d}" for i in range(n_features)]
    return frame


def validate_secom(
    data: pd.DataFrame,
    expected_rows: int | None,
    expected_features: int | None,
    expected_fails: int | None,
) -> None:
    """Raise ValueError if the loaded frame does not match the documented contract."""
    feature_cols = [c for c in data.columns if c.startswith("f")]
    if expected_rows is not None and len(data) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(data)}")
    if expected_features is not None and len(feature_cols) != expected_features:
        raise ValueError(f"Expected {expected_features} features, found {len(feature_cols)}")
    if not data["label"].isin([0, 1]).all():
        raise ValueError("label must contain only 0 and 1")
    if not data["timestamp"].is_monotonic_increasing:
        raise ValueError("Timestamps are not sorted. Sort before any time-aware split.")
    if expected_fails is not None and int(data["label"].sum()) != expected_fails:
        raise ValueError(f"Expected {expected_fails} fails, found {int(data['label'].sum())}")


def load_secom(
    raw_dir: Path,
    expected_rows: int | None = 1567,
    expected_features: int | None = 590,
    expected_fails: int | None = 104,
) -> pd.DataFrame:
    """Load SECOM as one frame sorted by timestamp: timestamp, label, f000..f589."""
    labels = read_labels(raw_dir / LABELS_FILE)
    n_features = expected_features if expected_features is not None else _infer_width(raw_dir)
    features = read_features(raw_dir / FEATURES_FILE, n_features=n_features)
    if len(labels) != len(features):
        raise ValueError(f"Row mismatch: {len(features)} feature rows vs {len(labels)} labels")

    data = pd.concat([labels, features], axis=1)
    data = data.sort_values("timestamp", kind="stable").reset_index(drop=True)
    validate_secom(data, expected_rows, expected_features, expected_fails)
    return data


def _infer_width(raw_dir: Path) -> int:
    with (raw_dir / FEATURES_FILE).open("r", encoding="utf-8") as handle:
        first = handle.readline()
    return len(first.split())
