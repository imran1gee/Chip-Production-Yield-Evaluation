from pathlib import Path

import pytest

from semiyield.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_secom_config_loads() -> None:
    config = load_config(REPO_ROOT / "configs" / "secom.yaml")
    assert config.dataset == "secom"
    assert config.expected_rows == 1567
    assert config.sources[0].extract is True


def test_wm811k_config_is_manual() -> None:
    config = load_config(REPO_ROOT / "configs" / "wm811k.yaml")
    source = config.sources[0]
    assert source.url is None
    assert source.manual_instructions is not None


def test_non_mapping_config_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad)
