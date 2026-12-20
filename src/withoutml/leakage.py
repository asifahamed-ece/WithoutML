"""Train-set leakage guard for the public benchmark corpus.

RescuePulse's committed ``datasets/manifest.csv`` is the manifest its CNN
was trained from: ``scripts/extract_features.py`` reads it (falling back
from ``manifest_clean.csv``) and ``scripts/train_model.py`` trains on the
features it produces.  Several of its entries are the *same recordings*
as files in the public Sci Data 2022 release — 730 of the 902
``Road Noises`` files and 50 of the 932 ``Emergency Vehicle Sirens`` files
share an exact filename with an upstream manifest row, and every one of
those overlaps agrees with its class label.

Scoring the CNN on waveforms it was trained on would not be a benchmark,
so :func:`corpus.build_corpus.build_public_corpus` drops every public file
whose basename appears in the upstream manifest.  The DSP detector is
untrained, so the exclusion costs it nothing, and excluding the same files
from both classes keeps the comparison on identical audio.

Matching is by basename because upstream ships no audio: the pinned
``manifest.csv`` records the original filenames but the WAVs themselves
are not in the repository, so content hashing is impossible here.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .paths import REPO_ROOT

__all__ = [
    "UPSTREAM_TRAINING_MANIFEST",
    "upstream_training_manifest_path",
    "load_upstream_training_names",
    "split_leaked",
]

#: Upstream path of the CNN training manifest, pinned in ``paths.py``.
UPSTREAM_TRAINING_MANIFEST = "datasets/manifest.csv"


def upstream_training_manifest_path() -> Path:
    """Local path of the pinned upstream training manifest."""
    return REPO_ROOT / "reference" / "assets" / UPSTREAM_TRAINING_MANIFEST


def load_upstream_training_names(path: str | Path | None = None) -> frozenset[str]:
    """Basenames of every audio file the upstream CNN was trained on.

    Reads the pinned ``datasets/manifest.csv`` and returns the union of its
    ``filename`` and ``original_file`` columns, reduced to basenames.

    Raises:
        FileNotFoundError: When the manifest has not been fetched. The
            builder fails closed rather than silently scoring on leaked
            audio.
    """
    manifest = Path(path) if path is not None else upstream_training_manifest_path()
    if not manifest.is_file():
        raise FileNotFoundError(
            f"upstream training manifest not found: {manifest}\n"
            "Run `python scripts/fetch_upstream_assets.py` to fetch the "
            "pinned assets; without it the public corpus cannot exclude the "
            "recordings the upstream CNN was trained on."
        )
    names: set[str] = set()
    with open(manifest, "r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for key in ("filename", "original_file"):
                value = (row.get(key) or "").strip()
                if value:
                    names.add(Path(value).name)
    return frozenset(names)


def split_leaked(
    paths, blocked: frozenset[str] | set[str]
) -> tuple[list, list]:
    """Partition ``paths`` into ``(kept, leaked)`` by basename.

    Order is preserved in both lists so callers stay deterministic.
    """
    kept: list = []
    leaked: list = []
    for path in paths:
        name = path.name if isinstance(path, Path) else Path(str(path)).name
        (leaked if name in blocked else kept).append(path)
    return kept, leaked
