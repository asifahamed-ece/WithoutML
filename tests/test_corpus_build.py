"""Offline tests for the corpus builder (synthetic fixtures only, tmp_path)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from withoutml.corpus import (  # noqa: E402
    build_synthetic_corpus,
    make_synthetic_noise,
    make_synthetic_siren,
    mix_at_snr,
    resample_mono_16k,
    split_sources,
    write_manifest,
)

SR = 16000
REQUIRED_FIELDS = {
    "item_id", "path", "label", "split", "mode", "snr_db", "siren_type",
    "noise_type", "onset_s", "duration_s", "source_id", "sha256",
}
SNR_MIXES = {-5.0, 0.0, 5.0, 10.0, 15.0}
ONSETS = {0.0, 0.26, 0.52, 0.78, 1.04}


def _measured_snr_db(siren: np.ndarray, mixed: np.ndarray) -> float:
    s = np.asarray(siren, dtype=np.float64)
    resid = np.asarray(mixed, dtype=np.float64) - s
    return float(10.0 * np.log10(np.mean(s**2) / np.mean(resid**2)))


def _fft_peak_freq(x: np.ndarray, sr: int = SR) -> float:
    spec = np.abs(np.fft.rfft(np.asarray(x, dtype=np.float64)))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    spec[0] = 0.0
    return float(freqs[int(np.argmax(spec))])


def _window_peaks(x: np.ndarray, sr: int = SR, win_s: float = 0.1) -> list[float]:
    n = int(win_s * sr)
    return [_fft_peak_freq(x[i:i + n], sr) for i in range(0, len(x) - n + 1, n)]


# ---------------------------------------------------------------------------
# resample_mono_16k
# ---------------------------------------------------------------------------

def test_resample_mono_16k_from_44100():
    sr = 44100
    t = np.arange(sr) / sr
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    y = resample_mono_16k(x, sr)
    assert y.dtype == np.float32 and y.ndim == 1
    assert len(y) == pytest.approx(SR, rel=0.01)
    assert _fft_peak_freq(y) == pytest.approx(440, abs=15)


def test_resample_mono_16k_stereo_and_passthrough():
    sr = 22050
    t = np.arange(sr) / sr
    mono = 0.5 * np.sin(2 * np.pi * 330 * t)
    stereo = np.column_stack([mono, mono]).astype(np.float32)
    y = resample_mono_16k(stereo, sr)
    assert y.shape == (SR,)
    z = resample_mono_16k(mono.astype(np.float32), SR)
    assert z.dtype == np.float32 and len(z) == sr
    assert np.allclose(z, mono, atol=1e-6)


# ---------------------------------------------------------------------------
# mix_at_snr
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("snr_db", [-5.0, 0.0, 10.0])
def test_mix_at_snr_within_1db(snr_db):
    rng = np.random.default_rng(7)
    siren = make_synthetic_siren("wail", 3.0, SR, np.random.default_rng(1))
    noise = make_synthetic_noise("white", 3.0, SR, np.random.default_rng(2))
    mixed = mix_at_snr(siren, noise, snr_db, rng)
    assert len(mixed) == len(siren)
    assert abs(_measured_snr_db(siren, mixed) - snr_db) <= 1.0


def test_mix_at_snr_pads_and_trims_noise():
    siren = make_synthetic_siren("yelp", 2.0, SR, np.random.default_rng(3))
    short = make_synthetic_noise("pink", 0.5, SR, np.random.default_rng(4))
    long = make_synthetic_noise("brown", 6.0, SR, np.random.default_rng(5))
    for noise in (short, long):
        m1 = mix_at_snr(siren, noise, 5.0, np.random.default_rng(99))
        m2 = mix_at_snr(siren, noise, 5.0, np.random.default_rng(99))
        assert len(m1) == len(siren)
        assert np.array_equal(m1, m2)  # deterministic for same rng seed
        assert abs(_measured_snr_db(siren, m1) - 5.0) <= 1.0


# ---------------------------------------------------------------------------
# Synthetic sirens / noise
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind,lo,hi", [
    ("wail", 600.0, 1500.0),
    ("yelp", 700.0, 1700.0),
    ("hi_lo", 700.0, 1200.0),
])
def test_synthetic_siren_dominant_frequency(kind, lo, hi):
    x = make_synthetic_siren(kind, 3.0, SR, np.random.default_rng(42))
    assert x.dtype == np.float32 and len(x) == 3 * SR
    assert np.max(np.abs(x)) <= 1.0
    peak = _fft_peak_freq(x)
    assert lo * 0.8 <= peak <= hi * 1.2
    # Short-window peaks must travel to (near) both ends of the sweep.
    peaks = _window_peaks(x)
    span = hi - lo
    assert min(peaks) <= lo + 0.3 * span
    assert max(peaks) >= hi - 0.3 * span


def test_synthetic_siren_custom_range_and_bad_kind():
    x = make_synthetic_siren("wail", 2.0, SR, np.random.default_rng(0), f_lo=500, f_hi=900)
    peaks = _window_peaks(x)
    assert max(peaks) <= 900 * 1.2
    assert min(peaks) >= 500 * 0.8
    with pytest.raises(ValueError):
        make_synthetic_siren("chirp", 1.0, SR, np.random.default_rng(0))


def test_synthetic_noise_kinds_and_determinism():
    for kind in ("white", "pink", "brown"):
        a = make_synthetic_noise(kind, 2.0, SR, np.random.default_rng(11))
        b = make_synthetic_noise(kind, 2.0, SR, np.random.default_rng(11))
        assert np.array_equal(a, b)
        assert len(a) == 2 * SR and np.all(np.isfinite(a))
        assert 0.05 < float(np.sqrt(np.mean(a.astype(np.float64) ** 2))) < 0.5


def _band_density(x: np.ndarray, lo: float, hi: float) -> float:
    spec = np.abs(np.fft.rfft(x.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / SR)
    m = (freqs >= lo) & (freqs < hi)
    return float(spec[m].sum() / max(hi - lo, 1))


def test_synthetic_noise_spectral_shapes():
    # Expected average power densities: brown falls fastest, then pink, then white.
    ratios = {}
    for kind in ("white", "pink", "brown"):
        x = make_synthetic_noise(kind, 4.0, SR, np.random.default_rng(3))
        ratios[kind] = _band_density(x, 50, 500) / _band_density(x, 3000, 6000)
    assert ratios["brown"] > ratios["pink"] > ratios["white"]


# ---------------------------------------------------------------------------
# split_sources
# ---------------------------------------------------------------------------

def test_split_sources_disjoint_stratified_deterministic():
    ids = [f"s{i:02d}" for i in range(20)] + [f"n{i:02d}" for i in range(20)]
    labels = {sid: (1 if sid.startswith("s") else 0) for sid in ids}
    dev, test = split_sources(ids, labels, seed=42, test_frac=0.3)
    assert set(dev).isdisjoint(test)
    assert set(dev) | set(test) == set(ids)
    # Stratified: 30% of each label (6/20) in test.
    assert sum(labels[s] for s in test) == 6
    assert sum(1 - labels[s] for s in test) == 6
    dev2, test2 = split_sources(ids, labels, seed=42, test_frac=0.3)
    assert dev == dev2 and test == test2


def test_split_sources_sequence_labels_and_singletons():
    ids = ["a", "b", "c", "d"]
    dev, test = split_sources(ids, [1, 1, 0, 0], seed=1, test_frac=0.5)
    assert set(dev).isdisjoint(test) and set(dev) | set(test) == set(ids)
    # A label with one source stays in dev (never test-only).
    dev, test = split_sources(["x", "y"], {"x": 1, "y": 0}, seed=1, test_frac=0.5)
    assert set(test) == set() and set(dev) == {"x", "y"}


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def _record(item_id="item0"):
    return {
        "item_id": item_id,
        "path": f"siren/{item_id}.wav",
        "label": 1,
        "split": "dev",
        "mode": "clip",
        "snr_db": None,
        "siren_type": "wail",
        "noise_type": None,
        "onset_s": 0.0,
        "duration_s": 3.0,
        "source_id": "src0",
        "sha256": "0" * 64,
    }


def test_write_manifest_round_trip(tmp_path):
    path = tmp_path / "nested" / "manifest.jsonl"
    records = [_record("a"), {**_record("b"), "snr_db": 5.0, "label": 0, "split": "test"}]
    write_manifest(records, path)
    loaded = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert loaded == records
    for rec in loaded:
        assert REQUIRED_FIELDS <= set(rec)
    assert loaded[0]["snr_db"] is None  # JSON null round-trips


# ---------------------------------------------------------------------------
# build_synthetic_corpus
# ---------------------------------------------------------------------------

def _check_corpus(out_dir: Path, records):
    assert records, "empty corpus"
    assert all(REQUIRED_FIELDS <= set(r) for r in records)
    assert all(r["label"] in (0, 1) for r in records)
    assert all(r["split"] in ("dev", "test") for r in records)
    assert {r["mode"] for r in records} == {"clip", "stream", "noise_stream"}
    # Coverage: every SNR mix, every stream onset phase, both siren labels.
    assert SNR_MIXES <= {r["snr_db"] for r in records if r["snr_db"] is not None}
    assert ONSETS <= {r["onset_s"] for r in records if r["mode"] == "stream"}
    assert {"wail", "yelp", "hi_lo"} <= {r["siren_type"] for r in records if r["label"] == 1}
    # No source crosses the split.
    split_by_source = {}
    for r in records:
        prev = split_by_source.setdefault(r["source_id"], r["split"])
        assert prev == r["split"], f"source {r['source_id']} crosses split"
    # Files exist, are 16 kHz mono PCM16, and match declared durations.
    from scipy.io import wavfile

    for r in records:
        f = out_dir / r["path"]
        assert f.is_file(), f"missing {f}"
        sr, data = wavfile.read(str(f))
        assert sr == SR and data.ndim == 1 and data.dtype == np.int16
        assert len(data) == pytest.approx(r["duration_s"] * SR, abs=2)


def test_build_synthetic_corpus(tmp_path):
    out = tmp_path / "processed"
    records = build_synthetic_corpus(out, seed=42)
    _check_corpus(out, records)
    item_ids = [r["item_id"] for r in records]
    assert len(item_ids) == len(set(item_ids))


def test_build_synthetic_corpus_deterministic(tmp_path):
    out1, out2 = tmp_path / "a", tmp_path / "b"
    r1 = build_synthetic_corpus(out1, seed=123)
    r2 = build_synthetic_corpus(out2, seed=123)
    assert [r["sha256"] for r in r1] == [r["sha256"] for r in r2]
    assert [r["item_id"] for r in r1] == [r["item_id"] for r in r2]
    assert [r["split"] for r in r1] == [r["split"] for r in r2]


# ---------------------------------------------------------------------------
# build_corpus.py CLI (synthetic-only smoke)
# ---------------------------------------------------------------------------

def test_build_corpus_cli_synthetic_only(tmp_path):
    manifest = tmp_path / "manifests" / "benchmark_v1.jsonl"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "corpus" / "build_corpus.py"),
         "--raw", str(tmp_path / "raw-absent"),
         "--out", str(tmp_path / "processed"),
         "--manifest", str(manifest)],
        capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    assert "WARN" in proc.stderr  # public corpus absent -> synthetic fallback
    assert manifest.is_file()
    records = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    assert records
    assert all(REQUIRED_FIELDS <= set(r) for r in records)
    assert (manifest.parent / ".gitkeep").is_file()
