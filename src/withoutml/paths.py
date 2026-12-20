"""Canonical repo-relative paths and the pinned upstream reference."""

from __future__ import annotations

from pathlib import Path

# src/withoutml/paths.py -> parents: [0]=withoutml, [1]=src, [2]=repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]

UPSTREAM_DIR = REPO_ROOT / "reference" / "assets"
CORPUS_RAW = REPO_ROOT / "corpus" / "raw"
CORPUS_PROCESSED = REPO_ROOT / "corpus" / "processed"

UPSTREAM_REPO = "asifahamed-ece/RescuePulse"
PINNED_COMMIT = "4f580a6d646d8baa831073b49fee791f3e9b249f"

# Pinned assets, in the order listed in reference/UPSTREAM.md.
REQUIRED_ASSETS: tuple[str, ...] = (
    "models/siren_classifier_quantized.tflite",
    "models/model_config.h",
    "Rescue_Pulse_PIO/src/mel_tables.h",
    "Rescue_Pulse_PIO/src/test_vectors.h",
    "Rescue_Pulse_PIO/src/model_data.cc",
    "datasets/manifest.csv",
)

EXPECTED_ASSET_SIZES: dict[str, int] = {
    "models/siren_classifier_quantized.tflite": 108392,
    "models/model_config.h": 1171,
    "Rescue_Pulse_PIO/src/mel_tables.h": 206851,
    "Rescue_Pulse_PIO/src/test_vectors.h": 259366,
    "Rescue_Pulse_PIO/src/model_data.cc": 668643,
    "datasets/manifest.csv": 88992,
}
