import hashlib
from pathlib import Path

import pytest

from semiyield.config import DatasetConfig, DatasetSource
from semiyield.data.download import _ensure_source, _verify, sha256_of


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    target = tmp_path / "sample.bin"
    payload = b"yield engineering" * 1000
    target.write_bytes(payload)
    assert sha256_of(target) == hashlib.sha256(payload).hexdigest()


def test_verify_raises_on_mismatch(tmp_path: Path) -> None:
    target = tmp_path / "sample.bin"
    target.write_bytes(b"abc")
    source = DatasetSource(name="s", filename="sample.bin", sha256="0" * 64)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        _verify(source, target)


def test_verify_accepts_matching_hash(tmp_path: Path) -> None:
    target = tmp_path / "sample.bin"
    target.write_bytes(b"abc")
    expected = hashlib.sha256(b"abc").hexdigest()
    source = DatasetSource(name="s", filename="sample.bin", sha256=expected)
    assert _verify(source, target) == expected


def test_missing_manual_source_gives_instructions(tmp_path: Path) -> None:
    source = DatasetSource(
        name="manual",
        filename="LSWMD.pkl",
        url=None,
        manual_instructions="Download it from Kaggle.",
    )
    with pytest.raises(FileNotFoundError, match="Download it from Kaggle"):
        _ensure_source(source, tmp_path)


def test_dataset_config_is_frozen_model(tmp_path: Path) -> None:
    config = DatasetConfig(
        dataset="demo",
        raw_dir=tmp_path,
        processed_dir=tmp_path,
        sources=[],
    )
    assert config.seed == 42
