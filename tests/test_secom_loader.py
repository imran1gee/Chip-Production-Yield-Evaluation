"""Loader tests on a tiny synthetic fixture. These check parsing logic only, not any result."""

from pathlib import Path

import pandas as pd
import pytest

from semiyield.data.secom import load_secom, read_labels, validate_secom


def _write_fixture(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Deliberately out of time order so the sort is exercised.
    (raw_dir / "secom_labels.data").write_text(
        '1 "19/07/2008 11:55:00"\n'
        '-1 "19/07/2008 09:00:00"\n'
        '-1 "20/07/2008 08:00:00"\n',
        encoding="utf-8",
    )
    (raw_dir / "secom.data").write_text(
        "1.0 NaN 3.0\n"
        "4.0 5.0 6.0\n"
        "7.0 8.0 9.0\n",
        encoding="utf-8",
    )


def test_read_labels_maps_fail_to_one(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    labels = read_labels(tmp_path / "secom_labels.data")
    assert list(labels["label"]) == [1, 0, 0]
    assert labels["timestamp"].iloc[0] == pd.Timestamp("2008-07-19 11:55:00")


def test_load_secom_sorts_by_time_and_keeps_alignment(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    data = load_secom(
        tmp_path,
        expected_rows=3,
        expected_features=3,
        expected_fails=1,
    )
    assert data["timestamp"].is_monotonic_increasing
    # The earliest timestamp (09:00, a pass) is the second line of the label file, so it pairs with
    # the second feature row, whose first value is 4.0.
    assert data.loc[0, "f000"] == 4.0
    assert data.loc[0, "label"] == 0
    assert pd.isna(data.loc[1, "f001"])


def test_load_secom_rejects_wrong_feature_count(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    with pytest.raises(ValueError, match="expected 4 columns"):
        load_secom(tmp_path, expected_rows=3, expected_features=4, expected_fails=1)


def test_validate_flags_wrong_fail_count(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    data = load_secom(tmp_path, expected_rows=3, expected_features=3, expected_fails=None)
    with pytest.raises(ValueError, match="fails"):
        validate_secom(data, expected_rows=3, expected_features=3, expected_fails=5)
