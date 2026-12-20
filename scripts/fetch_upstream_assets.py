#!/usr/bin/env python3
"""Fetch pinned upstream assets via ``gh api`` into ``reference/assets/``.

Idempotent: files already present whose size and SHA-256 match
``reference/upstream.lock.json`` are verified and left untouched; only
missing or mismatched files are downloaded. The lockfile is rewritten
only when its content would change.

CLI: ``python scripts/fetch_upstream_assets.py`` prints PASS lines.
"""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(REPO_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from withoutml.paths import (  # noqa: E402
    EXPECTED_ASSET_SIZES,
    PINNED_COMMIT,
    REQUIRED_ASSETS,
    UPSTREAM_DIR,
    UPSTREAM_REPO,
)

LOCKFILE_PATH = REPO_ROOT / "reference" / "upstream.lock.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch_bytes(upstream_path: str) -> bytes:
    """Return decoded file bytes for ``upstream_path`` at the pinned commit."""
    endpoint = (
        f"repos/{UPSTREAM_REPO}/contents/{upstream_path}?ref={PINNED_COMMIT}"
    )
    try:
        proc = subprocess.run(
            ["gh", "api", endpoint],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "gh CLI not found on PATH; install GitHub CLI and run "
            "`gh auth login` before fetching upstream assets"
        ) from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"gh api failed for {upstream_path} at {PINNED_COMMIT} "
            f"(exit {proc.returncode}): {detail}"
        )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"gh api returned invalid JSON for {upstream_path}: {exc}"
        ) from exc
    content = payload.get("content")
    if not content:
        raise RuntimeError(
            f"gh api response for {upstream_path} has no 'content' field"
        )
    try:
        return base64.b64decode("".join(content.split()))
    except ValueError as exc:
        raise RuntimeError(
            f"failed to base64-decode gh api content for {upstream_path}: {exc}"
        ) from exc


def _entry(upstream_path: str, size: int, sha256: str) -> dict[str, object]:
    return {
        "path": upstream_path,
        "size": size,
        "sha256": sha256,
        "commit": PINNED_COMMIT,
    }


def _load_lock_entries() -> dict[str, dict[str, object]]:
    """Return existing lock entries keyed by path (empty if absent/invalid)."""
    if not LOCKFILE_PATH.is_file():
        return {}
    try:
        data = json.loads(LOCKFILE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    entries: dict[str, dict[str, object]] = {}
    for raw in data.get("files", []):
        if isinstance(raw, dict) and isinstance(raw.get("path"), str):
            entries[raw["path"]] = raw
    return entries


def _is_verified(
    local_path: Path,
    upstream_path: str,
    entry: dict[str, object] | None,
) -> bool:
    if entry is None or not local_path.is_file():
        return False
    if entry.get("commit") != PINNED_COMMIT:
        return False
    if entry.get("size") != EXPECTED_ASSET_SIZES[upstream_path]:
        return False
    if local_path.stat().st_size != EXPECTED_ASSET_SIZES[upstream_path]:
        return False
    return _sha256_file(local_path) == entry.get("sha256")


def fetch_all() -> dict[str, Path]:
    """Ensure all pinned assets are present under ``reference/assets/``.

    Returns a mapping of upstream path to local path. Writes
    ``reference/upstream.lock.json``; a repeat run with everything
    verified is a no-op.
    """
    existing = _load_lock_entries()
    results: dict[str, Path] = {}
    entries: dict[str, dict[str, object]] = {}

    for upstream_path in REQUIRED_ASSETS:
        local_path = UPSTREAM_DIR / upstream_path
        entry = existing.get(upstream_path)
        if _is_verified(local_path, upstream_path, entry):
            assert entry is not None  # for type checkers; _is_verified implies it
            entries[upstream_path] = _entry(
                upstream_path,
                int(entry["size"]),  # type: ignore[arg-type]
                str(entry["sha256"]),
            )
            results[upstream_path] = local_path
            continue

        data = _fetch_bytes(upstream_path)
        expected_size = EXPECTED_ASSET_SIZES[upstream_path]
        if len(data) != expected_size:
            raise RuntimeError(
                f"size mismatch for {upstream_path}: expected "
                f"{expected_size} bytes, got {len(data)} bytes"
            )
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
        tmp_path.write_bytes(data)
        tmp_path.replace(local_path)
        entries[upstream_path] = _entry(
            upstream_path, len(data), _sha256_bytes(data)
        )
        results[upstream_path] = local_path

    payload: dict[str, object] = {
        "repo": UPSTREAM_REPO,
        "commit": PINNED_COMMIT,
        "files": [entries[path] for path in REQUIRED_ASSETS],
    }
    lock_text = json.dumps(payload, indent=2) + "\n"
    if (
        not LOCKFILE_PATH.is_file()
        or LOCKFILE_PATH.read_text(encoding="utf-8") != lock_text
    ):
        LOCKFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOCKFILE_PATH.write_text(lock_text, encoding="utf-8")

    return results


def main() -> int:
    try:
        fetched = fetch_all()
    except RuntimeError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1
    for upstream_path in REQUIRED_ASSETS:
        local_path = fetched[upstream_path]
        rel = local_path.relative_to(REPO_ROOT)
        print(
            f"PASS {upstream_path} ({local_path.stat().st_size} bytes) -> {rel}"
        )
    print(f"PASS lockfile -> {LOCKFILE_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
