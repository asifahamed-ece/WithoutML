#!/usr/bin/env python3
"""Build a labelled siren/horn/tonal-sound dev manifest from ESC-50.

The main corpus has no labelled horns, so DSP tuning could not see that the
detector fired on them. This adds ESC-50 sirens, car horns and other tonal
sounds to the *dev* split only; never use these clips for final results.

Recordings used to train the upstream CNN are excluded. Upstream renamed
ESC-50 files with underscores (``1_100032_A_0.wav``), so names are compared
after normalising ``-`` to ``_``, and every clip from a matching Freesound
source is dropped. ESC-50 is CC BY-NC; audio and manifest stay gitignored.

Usage:
    python corpus/build_esc50_dev.py
"""
from __future__ import annotations

import csv
import sys
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from withoutml.corpus import (  # noqa: E402
    resample_mono_16k,
    write_manifest,
    write_pcm16_wav,
)
from withoutml.leakage import load_upstream_training_names  # noqa: E402

BASE_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master"
RAW = REPO_ROOT / "corpus" / "raw" / "esc50"
OUT = REPO_ROOT / "corpus" / "processed" / "esc50"
MANIFEST = REPO_ROOT / "corpus" / "manifests" / "esc50_dev.jsonl"
CATEGORIES = (
    "siren", "car_horn", "engine", "train", "clock_alarm", "church_bells", "crying_baby",
)
TARGET_RMS = 0.1  # same level as the main corpus


def select_rows(rows: list[dict], training_names: frozenset[str]) -> list[dict]:
    """Rows in the wanted categories whose source the CNN was not trained on."""
    trained = {name.replace("-", "_") for name in training_names}
    leaked = {r["src_file"] for r in rows if r["filename"].replace("-", "_") in trained}
    return [
        r for r in rows if r["category"] in CATEGORIES and r["src_file"] not in leaked
    ]


def _fetch(relative: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{BASE_URL}/{relative}", timeout=60) as resp:
        dest.write_bytes(resp.read())


def main() -> int:
    training_names = load_upstream_training_names()
    _fetch("meta/esc50.csv", RAW / "esc50.csv")
    with open(RAW / "esc50.csv", newline="", encoding="utf-8") as handle:
        selected = select_rows(list(csv.DictReader(handle)), training_names)

    records = []
    for row in selected:
        raw = RAW / "audio" / row["filename"]
        _fetch(f"audio/{row['filename']}", raw)
        audio, sr = sf.read(raw)
        pcm = resample_mono_16k(audio, sr)
        rms = float(np.sqrt(np.mean(pcm**2)))
        if rms > 0.0:
            pcm = np.clip(pcm * (TARGET_RMS / rms), -1.0, 1.0)
        sha256 = write_pcm16_wav(OUT / row["filename"], pcm)
        label = int(row["category"] == "siren")
        records.append(
            {
                "item_id": f"esc50_{Path(row['filename']).stem}",
                "source_id": f"esc50_{row['src_file']}",
                "split": "dev",
                "label": label,
                "mode": "clip",
                "path": f"esc50/{row['filename']}",
                "sha256": sha256,
                "onset_s": 0.0,
                "duration_s": len(pcm) / 16000.0,
                "snr_db": None,
                "siren_type": "esc50" if label else None,
                "noise_type": None if label else row["category"],
            }
        )
    write_manifest(records, MANIFEST)
    print(f"wrote {len(records)} dev rows to {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
