"""Offline tests for the pinned upstream manifest (paths, commit, lockfile).

Download-dependent assertions skip when assets/lockfile are absent, so
this file passes before ``scripts/fetch_upstream_assets.py`` has run.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from withoutml.paths import (
    CORPUS_PROCESSED,
    CORPUS_RAW,
    EXPECTED_ASSET_SIZES,
    PINNED_COMMIT,
    REPO_ROOT,
    REQUIRED_ASSETS,
    UPSTREAM_DIR,
)

EXPECTED_COMMIT = "4f580a6d646d8baa831073b49fee791f3e9b249f"
EXPECTED_ASSETS: dict[str, int] = {
    "models/siren_classifier_quantized.tflite": 108392,
    "models/model_config.h": 1171,
    "Rescue_Pulse_PIO/src/mel_tables.h": 206851,
    "Rescue_Pulse_PIO/src/test_vectors.h": 259366,
    "Rescue_Pulse_PIO/src/model_data.cc": 668643,
    "datasets/manifest.csv": 88992,
}
LOCKFILE_PATH = REPO_ROOT / "reference" / "upstream.lock.json"
UPSTREAM_MD_PATH = REPO_ROOT / "reference" / "UPSTREAM.md"


def _load_lockfile() -> dict:
    if not LOCKFILE_PATH.is_file():
        pytest.skip(
            "upstream.lock.json not generated yet; "
            "run scripts/fetch_upstream_assets.py"
        )
    return json.loads(LOCKFILE_PATH.read_text(encoding="utf-8"))


def test_pinned_commit() -> None:
    assert PINNED_COMMIT == EXPECTED_COMMIT
    assert EXPECTED_COMMIT in UPSTREAM_MD_PATH.read_text(encoding="utf-8")


def test_repo_paths() -> None:
    assert REPO_ROOT.is_dir()
    assert (REPO_ROOT / "src" / "withoutml").is_dir()
    assert UPSTREAM_DIR == REPO_ROOT / "reference" / "assets"
    assert CORPUS_RAW == REPO_ROOT / "corpus" / "raw"
    assert CORPUS_PROCESSED == REPO_ROOT / "corpus" / "processed"


def test_required_assets_match_upstream_md() -> None:
    text = UPSTREAM_MD_PATH.read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([^`]+)` \| (\d+) \|", text, flags=re.MULTILINE)
    assert rows, "no pinned-asset table found in reference/UPSTREAM.md"
    md_assets = {path: int(size) for path, size in rows}

    assert md_assets == EXPECTED_ASSETS
    assert {path: EXPECTED_ASSET_SIZES[path] for path in REQUIRED_ASSETS} == (
        EXPECTED_ASSETS
    )
    assert list(REQUIRED_ASSETS) == [path for path, _size in rows]


def test_lockfile_schema_and_sizes() -> None:
    data = _load_lockfile()
    assert data["repo"] == "asifahamed-ece/RescuePulse"
    assert data["commit"] == PINNED_COMMIT

    entries = data["files"]
    assert [entry["path"] for entry in entries] == list(REQUIRED_ASSETS)
    for entry in entries:
        assert set(entry) == {"path", "size", "sha256", "commit"}
        assert entry["size"] == EXPECTED_ASSETS[entry["path"]]
        assert entry["commit"] == PINNED_COMMIT
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])


def test_downloaded_assets_match_lockfile() -> None:
    data = _load_lockfile()
    entries = data["files"]
    missing = [
        entry["path"]
        for entry in entries
        if not (UPSTREAM_DIR / entry["path"]).is_file()
    ]
    if missing:
        pytest.skip(
            "upstream assets not downloaded yet: " + ", ".join(missing)
        )
    for entry in entries:
        local_path: Path = UPSTREAM_DIR / entry["path"]
        assert local_path.stat().st_size == entry["size"]
        digest = hashlib.sha256(local_path.read_bytes()).hexdigest()
        assert digest == entry["sha256"]
