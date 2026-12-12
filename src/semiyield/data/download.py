"""Download and verify raw datasets.

Usage:
    python -m semiyield.data.download configs/secom.yaml

Behaviour:
    * Files already present in raw_dir are not re-downloaded.
    * If a source has a pinned sha256, a mismatch is a hard error.
    * If no hash is pinned, the hash is recorded in MANIFEST.json and a warning is logged.
    * Sources without a URL must be placed manually; the error message says how.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from semiyield.config import DatasetConfig, DatasetSource, load_config

log = logging.getLogger(__name__)

_CHUNK_BYTES = 1 << 20  # 1 MiB


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path, timeout: float = 60.0) -> None:
    """Stream a URL to dest. Writes to a .part file first so partial downloads never look complete."""
    partial = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=_CHUNK_BYTES):
                if chunk:
                    handle.write(chunk)
    partial.replace(dest)


def _ensure_source(source: DatasetSource, raw_dir: Path) -> Path:
    dest = raw_dir / source.filename
    if dest.exists():
        log.info("Found %s, skipping download", dest)
        return dest
    if source.url is None:
        hint = source.manual_instructions or "Place the file there manually."
        raise FileNotFoundError(f"{dest} is missing. {hint}")
    log.info("Downloading %s", source.url)
    download_file(source.url, dest)
    return dest


def _verify(source: DatasetSource, path: Path) -> str:
    digest = sha256_of(path)
    if source.sha256 is None:
        log.warning(
            "No checksum pinned for %s. Recorded sha256=%s. Pin it in the config.",
            path.name,
            digest,
        )
    elif digest != source.sha256:
        raise ValueError(
            f"Checksum mismatch for {path.name}: expected {source.sha256}, got {digest}"
        )
    return digest


def fetch_dataset(config: DatasetConfig) -> dict[str, Any]:
    """Fetch, verify, and optionally extract every source. Returns the manifest that was written."""
    config.raw_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for source in config.sources:
        path = _ensure_source(source, config.raw_dir)
        digest = _verify(source, path)
        if source.extract:
            log.info("Extracting %s", path.name)
            with zipfile.ZipFile(path) as archive:
                archive.extractall(config.raw_dir)
        entries.append(
            {
                "name": source.name,
                "filename": source.filename,
                "url": source.url,
                "sha256": digest,
                "bytes": path.stat().st_size,
            }
        )
    manifest: dict[str, Any] = {
        "dataset": config.dataset,
        "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "files": entries,
    }
    (config.raw_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify a raw dataset.")
    parser.add_argument("config", type=Path, help="Path to a dataset YAML config")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config(args.config)
    try:
        fetch_dataset(config)
    except (FileNotFoundError, ValueError, requests.RequestException) as exc:
        log.error("%s", exc)
        return 1
    log.info("Done. Manifest written to %s", config.raw_dir / "MANIFEST.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
