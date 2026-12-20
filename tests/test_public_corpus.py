"""Offline tests for the public-corpus builder and the leakage guard.

Fixtures are written to ``tmp_path`` as tiny synthetic WAVs, so these tests
never need the 2.29 GB download and never touch the network.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "corpus"))

from withoutml.corpus import (  # noqa: E402
    PUBLIC_STREAM_ONSETS_S,
    PUBLIC_STREAM_S,
    SR,
    build_public_corpus,
    mix_at_snr,
    write_pcm16_wav,
)
from withoutml.leakage import (  # noqa: E402
    load_upstream_training_names,
    split_leaked,
    upstream_training_manifest_path,
)

import build_corpus  # noqa: E402  (corpus/build_corpus.py)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _tone(duration_s: float, freq: float = 1000.0, sr: int = SR) -> np.ndarray:
    """Swept siren-ish tone, so the DSP features have something to find."""
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f = freq * (1.0 + 0.25 * np.sin(2 * np.pi * 0.5 * t))
    phase = 2 * np.pi * np.cumsum(f) / sr
    sig = np.sin(phase) + 0.5 * np.sin(2 * phase)
    return (0.5 * sig / np.max(np.abs(sig))).astype(np.float32)


def _noise(duration_s: float, sr: int = SR, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sr))
    x = rng.standard_normal(n)
    return (0.25 * x / np.max(np.abs(x))).astype(np.float32)


def _write_manifest_csv(path: Path, names) -> Path:
    """Minimal upstream-style training manifest (filename,label,original_file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["filename,label,original_file,duration_sec"]
    for i, name in enumerate(names):
        lines.append(f"{name},{i % 2},{name},3.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def source_files(tmp_path: Path):
    """(siren_paths, noise_paths) as 4 real-ish WAVs each."""
    siren_dir = tmp_path / "raw" / "sci_data" / "Emergency Vehicle Sirens"
    noise_dir = tmp_path / "raw" / "sci_data" / "Road Noises"
    sirens = []
    noises = []
    for i in range(4):
        p = siren_dir / f"ambulance{i}.wav"
        write_pcm16_wav(p, _tone(9.0, 800.0 + 100 * i), SR)
        sirens.append(p)
    for i in range(4):
        p = noise_dir / f"road{i}.wav"
        write_pcm16_wav(p, _noise(9.0, seed=i), SR)
        noises.append(p)
    return sirens, noises


# ---------------------------------------------------------------------------
# Leakage guard
# ---------------------------------------------------------------------------

def test_load_upstream_training_names_reads_both_columns(tmp_path: Path) -> None:
    manifest = _write_manifest_csv(
        tmp_path / "manifest.csv", ["ambulance1.wav", "road2.wav"]
    )
    names = load_upstream_training_names(manifest)
    assert names == frozenset({"ambulance1.wav", "road2.wav"})


def test_load_upstream_training_names_missing_file_fails_closed(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError) as excinfo:
        load_upstream_training_names(tmp_path / "absent.csv")
    assert "fetch_upstream_assets" in str(excinfo.value)


def test_split_leaked_partitions_and_preserves_order() -> None:
    paths = [Path(f"road{i}.wav") for i in range(6)]
    kept, leaked = split_leaked(paths, {"road1.wav", "road4.wav"})
    assert [p.name for p in kept] == ["road0.wav", "road2.wav", "road3.wav", "road5.wav"]
    assert [p.name for p in leaked] == ["road1.wav", "road4.wav"]


def test_split_leaked_matches_basename_only() -> None:
    paths = [Path("a/b/road7.wav")]
    kept, leaked = split_leaked(paths, {"road7.wav"})
    assert not kept and [p.name for p in leaked] == ["road7.wav"]


def test_filter_leaked_drops_both_classes(source_files, tmp_path: Path) -> None:
    sirens, noises = source_files
    manifest = _write_manifest_csv(
        tmp_path / "train.csv", ["ambulance0.wav", "road0.wav"]
    )
    kept_s, kept_n = build_corpus.filter_leaked(sirens, noises, manifest)
    assert [p.name for p in kept_s] == ["ambulance1.wav", "ambulance2.wav", "ambulance3.wav"]
    assert [p.name for p in kept_n] == ["road1.wav", "road2.wav", "road3.wav"]


def test_pinned_manifest_is_the_upstream_training_manifest() -> None:
    """The pinned asset must be the file upstream trains from, not a copy."""
    path = upstream_training_manifest_path()
    if not path.is_file():
        pytest.skip("pinned upstream assets not fetched")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("filename,label,original_file")
    names = load_upstream_training_names(path)
    assert len(names) > 1000


# ---------------------------------------------------------------------------
# Public corpus builder
# ---------------------------------------------------------------------------

def _build(tmp_path: Path, sirens, noises, **kwargs):
    out = tmp_path / "processed"
    records = build_public_corpus(sirens, noises, out, seed=42, **kwargs)
    return out, records


def test_build_public_corpus_modes_and_files(source_files, tmp_path: Path) -> None:
    sirens, noises = source_files
    out, records = _build(tmp_path, sirens, noises)

    assert records
    assert {r["mode"] for r in records} == {"clip", "stream", "noise_stream"}
    assert all(r["siren_type"] == "public" for r in records if r["label"] == 1)
    assert all(r["noise_type"] == "public" for r in records if r["label"] == 0)

    from scipy.io import wavfile

    for record in records:
        path = out / record["path"]
        assert path.is_file(), f"missing {path}"
        sr, data = wavfile.read(str(path))
        assert sr == SR and data.ndim == 1 and data.dtype == np.int16
        assert len(data) == pytest.approx(record["duration_s"] * SR, abs=2)


def test_build_public_corpus_stream_shape_and_onsets(
    source_files, tmp_path: Path
) -> None:
    sirens, noises = source_files
    _, records = _build(tmp_path, sirens, noises, streams_per_siren=2)
    streams = [r for r in records if r["mode"] == "stream"]
    assert streams
    for record in streams:
        assert record["duration_s"] == pytest.approx(PUBLIC_STREAM_S)
        assert record["onset_s"] in PUBLIC_STREAM_ONSETS_S
        assert record["snr_db"] is not None
        # The siren must actually fit after the onset.
        assert record["duration_s"] - record["onset_s"] > 1.0


def test_build_public_corpus_no_source_crosses_split(
    source_files, tmp_path: Path
) -> None:
    sirens, noises = source_files
    _, records = _build(tmp_path, sirens, noises)
    split_of: dict[str, str] = {}
    for record in records:
        prev = split_of.setdefault(record["source_id"], record["split"])
        assert prev == record["split"], f"{record['source_id']} crosses split"
    # Both classes must appear in both splits for a usable comparison.
    for label in (0, 1):
        splits = {r["split"] for r in records if r["label"] == label}
        assert splits == {"dev", "test"}, f"label {label} splits: {splits}"


def test_build_public_corpus_deterministic(source_files, tmp_path: Path) -> None:
    sirens, noises = source_files
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    ra = build_public_corpus(sirens, noises, out_a, seed=7)
    rb = build_public_corpus(sirens, noises, out_b, seed=7)
    assert [r["sha256"] for r in ra] == [r["sha256"] for r in rb]
    assert [r["item_id"] for r in ra] == [r["item_id"] for r in rb]


def test_build_public_corpus_respects_source_caps(
    source_files, tmp_path: Path
) -> None:
    sirens, noises = source_files
    _, records = _build(
        tmp_path, sirens, noises, max_siren_sources=2, max_noise_sources=2
    )
    siren_sources = {r["source_id"] for r in records if r["label"] == 1}
    noise_sources = {r["source_id"] for r in records if r["label"] == 0}
    assert len(siren_sources) <= 2
    assert len(noise_sources) <= 2


def test_build_public_corpus_empty_inputs(tmp_path: Path) -> None:
    assert build_public_corpus([], [], tmp_path / "p") == []


def test_stream_snr_is_measured_not_nominal(source_files, tmp_path: Path) -> None:
    """A stream must hit its declared SNR within 1 dB after the onset.

    The bed is white noise and both sides are levelled before mixing, so the
    bed power is estimated from the pre-onset head and the siren power from
    ``tail - head``; for uncorrelated bed and siren this recovers the SNR
    the builder declared.
    """
    sirens, noises = source_files
    out, records = _build(tmp_path, sirens, noises, streams_per_siren=2)
    streams = [r for r in records if r["mode"] == "stream"]
    assert streams
    from scipy.io import wavfile

    for stream in streams:
        onset_n = int(round(stream["onset_s"] * SR))
        _sr, data = wavfile.read(str(out / stream["path"]))
        mixed = data.astype(np.float64) / 32767.0
        head, tail = mixed[:onset_n], mixed[onset_n:]
        assert head.size and tail.size
        p_bed = float(np.mean(head**2))
        p_tail = float(np.mean(tail**2))
        p_siren = p_tail - p_bed
        assert p_siren > 0.0, "siren power must be positive"
        measured = 10 * np.log10(p_siren / p_bed)
        assert measured == pytest.approx(stream["snr_db"], abs=1.0), (
            f"{stream['item_id']}: declared {stream['snr_db']} dB, "
            f"measured {measured:.2f} dB"
        )


def test_short_siren_is_looped_not_padded(tmp_path: Path) -> None:
    """A siren shorter than its stream window must still fill the window."""
    from withoutml.corpus import _loop_with_crossfade, _onset_aligned

    short = _tone(3.0).astype(np.float64)
    n = int(8.0 * SR)
    filled = _onset_aligned(short, n)
    assert filled.size == n
    # No silent tail: every 0.25 s block after the first 3 s carries energy.
    block = int(0.25 * SR)
    tail = filled[short.size:]
    energies = [
        float(np.sqrt(np.mean(tail[i:i + block] ** 2)))
        for i in range(0, len(tail) - block + 1, block)
    ]
    assert energies and min(energies) > 0.05
    # Looping keeps the recording's power (crossfade aside).
    assert np.sqrt(np.mean(filled**2)) == pytest.approx(
        np.sqrt(np.mean(short**2)), rel=0.1
    )
    # A long recording is returned verbatim from sample 0.
    long = _tone(9.0).astype(np.float64)
    assert np.array_equal(_onset_aligned(long, n), long[:n])
    # Crossfaded seams must not click: the looped tail's sample-to-sample
    # jump stays within the signal's own range.
    looped = _loop_with_crossfade(short, n)
    max_jump = float(np.max(np.abs(np.diff(looped))))
    assert max_jump < 2.0 * float(np.max(np.abs(short)))


def test_build_public_corpus_cli_include_public(
    source_files, tmp_path: Path
) -> None:
    """End-to-end CLI run: --include-public with a fake upstream manifest."""
    sirens, noises = source_files
    raw = tmp_path / "raw"
    manifest = tmp_path / "manifests" / "benchmark_v1.jsonl"
    train_manifest = _write_manifest_csv(
        tmp_path / "train.csv", ["ambulance0.wav", "road0.wav"]
    )
    argv = [
        "--raw", str(raw),
        "--out", str(tmp_path / "processed"),
        "--manifest", str(manifest),
        "--include-public",
        "--public-only",
    ]
    # Point the guard at the fake manifest via monkeypatched module global.
    original = build_corpus.load_upstream_training_names
    build_corpus.load_upstream_training_names = (  # type: ignore[assignment]
        lambda path=None: original(train_manifest)
    )
    try:
        rc = build_corpus.main(argv)
    finally:
        build_corpus.load_upstream_training_names = original  # type: ignore[assignment]
    assert rc == 0
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    assert rows
    # Source ids are renumbered after filtering, so assert on counts: the fake
    # manifest blocks 1 siren + 1 noise, leaving 3 of each.
    siren_sources = {r["source_id"] for r in rows if r["label"] == 1}
    noise_sources = {r["source_id"] for r in rows if r["label"] == 0}
    assert len(siren_sources) == 3
    assert len(noise_sources) == 3
