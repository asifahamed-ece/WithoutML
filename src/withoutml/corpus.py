"""Benchmark-corpus construction for the WithoutML siren experiment.

Public audio (see ``corpus/README.md`` for provenance) is one source, but
this module must work end-to-end on fully synthetic data alone: CI and
smoke tests never touch the network and never need the ~2.3 GB public
download.

Conventions
-----------
* Audio in memory is float32 mono at 16 kHz unless a function says otherwise.
* ``rng`` arguments accept a ``numpy`` ``Generator``, a ``RandomState``
  (converted deterministically), an int seed, a ``SeedSequence``, or ``None``.
* Manifest ``path`` fields are POSIX paths relative to the output
  directory the WAVs were written under (``out_dir / record["path"]``).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

__all__ = [
    "resample_mono_16k",
    "mix_at_snr",
    "make_synthetic_siren",
    "make_synthetic_noise",
    "split_sources",
    "write_manifest",
    "write_pcm16_wav",
    "build_synthetic_corpus",
    "build_public_corpus",
    "PUBLIC_STREAM_S",
    "PUBLIC_STREAM_ONSETS_S",
]

SR = 16000

SIREN_KINDS = ("wail", "yelp", "hi_lo")
NOISE_KINDS = ("white", "pink", "brown")

# Default fundamental ranges (Hz).
_SIREN_DEFAULT_RANGES: dict[str, tuple[float, float]] = {
    "wail": (600.0, 1500.0),
    "yelp": (700.0, 1700.0),
    "hi_lo": (700.0, 1200.0),
}

# Synthetic-corpus layout (see corpus/README.md).
SNR_MIXES_DB = (-5.0, 0.0, 5.0, 10.0, 15.0)
STREAM_ONSETS_S = (0.0, 0.26, 0.52, 0.78, 1.04)
_CLIP_S = 3.0
_STREAM_S = 12.0
_N_PER_SIREN_KIND = 3
_N_PER_NOISE_KIND = 3
_TEST_FRAC = 0.3

# Public-corpus layout. Real recordings are shorter than the synthetic ones
# (after leakage exclusion: median 7.2 s siren / 9.8 s road noise, and only
# ~56 siren files reach 12 s), so streams are 8 s: still 7.7x the ML block
# and ~2x its 4.16 s vote window, while keeping enough stream rows to measure
# latency and false alarms.
PUBLIC_STREAM_S = 8.0
PUBLIC_STREAM_ONSETS_S = (0.26, 0.52, 0.78, 1.04)
PUBLIC_SNR_MIXES_DB = (-5.0, 0.0, 5.0, 10.0, 15.0)
_PUBLIC_CLIP_S = 3.0
# Dev-only tuning re-scores every dev item once per candidate (~1,900 grid
# points), so the public build caps source counts to keep tuning in minutes
# while covering every SNR bucket and several onset phases.
PUBLIC_MAX_SIREN_SOURCES = 120
PUBLIC_MAX_NOISE_SOURCES = 120
PUBLIC_STREAMS_PER_SIREN = 2


# ---------------------------------------------------------------------------
# RNG helpers
# ---------------------------------------------------------------------------

def _as_rng(rng) -> np.random.Generator:
    """Coerce int / SeedSequence / RandomState / Generator / None to Generator."""
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    if isinstance(rng, np.random.SeedSequence):
        return np.random.default_rng(rng)
    if isinstance(rng, np.random.RandomState):
        # Derive a fresh Generator seed from the RandomState's stream so
        # callers passing a legacy RandomState still get determinism.
        return np.random.default_rng(int(rng.randint(0, 2**31 - 1)))
    # BitGenerator or anything default_rng accepts.
    return np.random.default_rng(rng)


def _rng_for(master_seed: int, *keys: int) -> np.random.Generator:
    """Deterministic per-item RNG from a master seed and integer keys."""
    entropy = [int(master_seed) % (2**32)]
    entropy.extend(int(k) % (2**32) for k in keys)
    return np.random.default_rng(np.random.SeedSequence(entropy))


# ---------------------------------------------------------------------------
# Basic audio utilities
# ---------------------------------------------------------------------------

def resample_mono_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Return float32 mono 16 kHz audio.

    2-D input is treated as ``(samples, channels)`` (soundfile/scipy
    convention) when the second axis looks like channels, or as
    ``(channels, samples)`` when only the first axis does. Integer inputs
    are scaled to approximately [-1, 1]. Resampling uses
    ``scipy.signal.resample_poly`` with the exact rational ratio
    ``16000 / sr`` reduced by gcd.
    """
    if sr is None or int(sr) <= 0:
        raise ValueError(f"sr must be a positive int, got {sr!r}")
    sr = int(sr)
    x = np.asarray(audio)
    if x.ndim == 0:
        raise ValueError("audio must be at least 1-D")
    if x.ndim > 1:
        if x.shape[1] <= 8 and x.shape[0] > x.shape[1]:
            x = x.mean(axis=1)
        elif x.shape[0] <= 8 and x.shape[1] > x.shape[0]:
            x = x.mean(axis=0)
        else:
            x = x.mean(axis=1)
        x = np.asarray(x).ravel()
    else:
        x = x.ravel()

    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)
        scale = max(abs(info.min), info.max)
        x = x.astype(np.float64) / float(scale) if scale else x.astype(np.float64)
    elif x.dtype == bool:
        x = x.astype(np.float64)
    else:
        x = x.astype(np.float64, copy=False)

    if x.size == 0:
        return np.empty(0, dtype=np.float32)
    if sr == SR:
        return x.astype(np.float32)

    from scipy.signal import resample_poly

    g = math.gcd(sr, SR)
    up, down = SR // g, sr // g
    y = resample_poly(x, up, down)
    return np.asarray(y, dtype=np.float32)


def _prepare_segment(noise: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Trim (random crop) or tile (random phase) noise to exactly ``n`` samples."""
    if noise.size == n:
        return noise
    if noise.size > n:
        if n <= 0:
            return noise[:0]
        start = int(rng.integers(0, noise.size - n + 1)) if noise.size > n else 0
        return noise[start:start + n]
    # Shorter: tile, rotated by a random phase so repeats are not sample-aligned.
    if noise.size == 0:
        return np.zeros(n, dtype=np.float64)
    reps = int(math.ceil(n / noise.size))
    tiled = np.tile(noise, reps)[:n + noise.size]
    start = int(rng.integers(0, noise.size)) if noise.size > 1 else 0
    return np.roll(tiled, -start)[:n]


def _noise_scale(siren: np.ndarray, noise_seg: np.ndarray, snr_db: float) -> float:
    p_s = float(np.mean(np.square(siren))) if siren.size else 0.0
    p_n = float(np.mean(np.square(noise_seg))) if noise_seg.size else 0.0
    if p_s <= 0.0 or p_n <= 0.0:
        return 0.0
    target_p_n = p_s / (10.0 ** (float(snr_db) / 10.0))
    return math.sqrt(target_p_n / p_n)


def mix_at_snr(siren, noise, snr_db, rng=None) -> np.ndarray:
    """Mix ``noise`` under ``siren`` at (measured) ``snr_db``.

    Noise is random-cropped or tiled (random phase) to the siren length,
    then scaled so that ``10*log10(P_siren / P_scaled_noise)`` equals
    ``snr_db`` up to float rounding -- comfortably within +/-1 dB.
    Deterministic for a seeded ``rng``. No clipping/normalisation is
    applied (that would corrupt the SNR); peak management happens when
    writing WAVs, by uniform scaling which preserves SNR.
    """
    s = np.asarray(siren, dtype=np.float64).ravel()
    n = np.asarray(noise, dtype=np.float64).ravel()
    if s.size == 0:
        return np.empty(0, dtype=np.float32)
    gen = _as_rng(rng)
    seg = _prepare_segment(n, s.size, gen)
    scale = _noise_scale(s, seg, float(snr_db))
    return (s + seg * scale).astype(np.float32)


def write_pcm16_wav(path, audio: np.ndarray, sr: int = SR) -> str:
    """Write mono PCM16 WAV (soundfile if available, else scipy); return sha256 of file bytes."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(audio, dtype=np.float64).ravel()
    data = np.rint(np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    try:
        import soundfile as sf

        sf.write(str(p), data, int(sr), subtype="PCM_16")
    except ImportError:
        from scipy.io import wavfile

        wavfile.write(str(p), int(sr), data)
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Synthetic sirens and noise
# ---------------------------------------------------------------------------

def make_synthetic_siren(
    kind: str,
    duration_s: float = 3.0,
    sr: int = 16000,
    rng=None,
    f_lo: float | None = None,
    f_hi: float | None = None,
) -> np.ndarray:
    """Synthetic emergency-siren tone, float32 mono at ``sr``.

    kinds:
      * ``wail``  -- slow smooth sweep f_lo -> f_hi -> f_lo, 6 s period.
      * ``yelp``  -- fast smooth sweep, 0.5-0.8 Hz repetition.
      * ``hi_lo`` -- alternating f_lo / f_hi tones, ~0.35-0.5 s each.

    Waveform is sine + 2 harmonics (amplitudes 1, 0.5, 0.25) with gentle
    AM, peak-normalised to 0.8, with 10 ms edge fades. Instantaneous
    frequency is integrated to phase so the waveform stays continuous
    (including across hi_lo switches).
    """
    if kind not in SIREN_KINDS:
        raise ValueError(f"unknown siren kind {kind!r}; expected one of {SIREN_KINDS}")
    if duration_s <= 0 or sr <= 0:
        raise ValueError("duration_s and sr must be positive")
    d_lo, d_hi = _SIREN_DEFAULT_RANGES[kind]
    lo = float(d_lo if f_lo is None else f_lo)
    hi = float(d_hi if f_hi is None else f_hi)
    if not (0 < lo < hi):
        raise ValueError(f"require 0 < f_lo < f_hi, got f_lo={lo} f_hi={hi}")

    gen = _as_rng(rng)
    n = int(round(float(duration_s) * int(sr)))
    if n <= 0:
        return np.empty(0, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / float(sr)

    if kind == "wail":
        period = 6.0
        freq = lo + (hi - lo) * (0.5 - 0.5 * np.cos(2.0 * np.pi * t / period))
    elif kind == "yelp":
        mod_hz = float(gen.uniform(0.5, 0.8))
        freq = lo + (hi - lo) * (0.5 - 0.5 * np.cos(2.0 * np.pi * mod_hz * t))
    else:  # hi_lo
        switch_s = float(gen.uniform(0.35, 0.5))
        idx = np.floor(t / switch_s).astype(np.int64)
        freq = np.where(idx % 2 == 0, lo, hi)

    phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
    sig = (
        np.sin(phase)
        + 0.5 * np.sin(2.0 * phase)
        + 0.25 * np.sin(3.0 * phase)
    )

    am_hz = float(gen.uniform(3.0, 6.0))
    am_depth = float(gen.uniform(0.08, 0.15))
    am_phase = float(gen.uniform(0.0, 2.0 * np.pi))
    sig = sig * (1.0 + am_depth * np.sin(2.0 * np.pi * am_hz * t + am_phase))

    peak = float(np.max(np.abs(sig))) if sig.size else 0.0
    if peak > 0:
        sig = sig * (0.8 / peak)

    fade = min(int(0.01 * int(sr)), n // 10)
    if fade > 1:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade))
        sig[:fade] *= ramp
        sig[-fade:] *= ramp[::-1]
    return sig.astype(np.float32)


def make_synthetic_noise(
    kind: str,
    duration_s: float = 3.0,
    sr: int = 16000,
    rng=None,
) -> np.ndarray:
    """Synthetic noise, float32 mono at ``sr``; RMS normalised to ~0.25.

    ``white`` / ``pink`` (1/f power) / ``brown`` (1/f^2 power) are made by
    FFT-shaping white Gaussian noise, mean-removed and peak-guarded.
    """
    if kind not in NOISE_KINDS:
        raise ValueError(f"unknown noise kind {kind!r}; expected one of {NOISE_KINDS}")
    if duration_s <= 0 or sr <= 0:
        raise ValueError("duration_s and sr must be positive")
    gen = _as_rng(rng)
    n = int(round(float(duration_s) * int(sr)))
    if n <= 0:
        return np.empty(0, dtype=np.float32)

    white = gen.standard_normal(n)
    if kind == "white":
        sig = white
    else:
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
        shape = np.ones_like(freqs)
        nz = freqs > 0
        if kind == "pink":
            shape[nz] = 1.0 / np.sqrt(freqs[nz])
        else:  # brown
            shape[nz] = 1.0 / freqs[nz]
        sig = np.fft.irfft(spec * shape, n=n)

    sig = sig - float(np.mean(sig))
    rms = float(np.sqrt(np.mean(np.square(sig)))) if sig.size else 0.0
    if rms > 0:
        sig = sig * (0.25 / rms)
    peak = float(np.max(np.abs(sig))) if sig.size else 0.0
    if peak > 0.95:
        sig = sig * (0.95 / peak)
    return sig.astype(np.float32)


# ---------------------------------------------------------------------------
# Source splitting (leakage-safe) and manifest I/O
# ---------------------------------------------------------------------------

def split_sources(source_ids, labels, seed: int = 42, test_frac: float = 0.3):
    """Stratified, deterministic dev/test split over *source* ids.

    ``labels`` may be a mapping ``source_id -> label`` or a sequence
    aligned with ``source_ids``. Splitting at source level is the leakage
    guard: every item derived from one source inherits that source's
    split, so no source ever appears on both sides.

    Returns ``(dev_ids, test_ids)`` as lists in original input order.
    A label with a single source always lands in dev.
    """
    ids: list = []
    seen: set = set()
    for sid in source_ids:
        key = sid if isinstance(sid, (str, int)) else str(sid)
        if key not in seen:
            seen.add(key)
            ids.append(sid)
    if isinstance(labels, Mapping):
        try:
            lab = [labels[sid] for sid in ids]
        except KeyError as exc:
            raise ValueError(f"label missing for source_id {exc.args[0]!r}") from exc
    else:
        lab_seq = list(labels)
        # Align with the (possibly de-duplicated) ids by first occurrence.
        first_idx: dict = {}
        raw_ids = list(source_ids)
        for i, sid in enumerate(raw_ids):
            key = sid if isinstance(sid, (str, int)) else str(sid)
            if key not in first_idx:
                first_idx[key] = i
        if len(lab_seq) != len(raw_ids):
            raise ValueError(
                f"labels length {len(lab_seq)} != source_ids length {len(raw_ids)}"
            )
        lab = []
        for sid in ids:
            key = sid if isinstance(sid, (str, int)) else str(sid)
            lab.append(lab_seq[first_idx[key]])

    if not (0.0 <= float(test_frac) <= 1.0):
        raise ValueError(f"test_frac must be in [0, 1], got {test_frac}")

    label_of = dict(zip(ids, lab))
    groups: dict = {}
    for sid, l in label_of.items():
        groups.setdefault(l, []).append(sid)

    gen = np.random.default_rng(int(seed))
    test_set: set = set()
    for l in sorted(groups, key=lambda v: (str(type(v).__name__), str(v))):
        members = list(groups[l])
        n = len(members)
        if n <= 1 or float(test_frac) <= 0.0:
            n_test = 0
        elif float(test_frac) >= 1.0:
            n_test = n - 1
        else:
            n_test = int(round(n * float(test_frac)))
            n_test = max(1, min(n - 1, n_test))
        if n_test:
            order = gen.permutation(n)
            for j in order[:n_test]:
                test_set.add(members[int(j)])

    dev_ids = [sid for sid in ids if sid not in test_set]
    test_ids = [sid for sid in ids if sid in test_set]
    return dev_ids, test_ids


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    return value


def write_manifest(records: Iterable[Mapping], path) -> Path:
    """Write records as JSONL (one JSON object per line), creating parent dirs."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        for rec in records:
            clean = {str(k): _jsonable(v) for k, v in dict(rec).items()}
            fh.write(json.dumps(clean, sort_keys=True))
            fh.write("\n")
    return p


# ---------------------------------------------------------------------------
# Synthetic corpus builder
# ---------------------------------------------------------------------------

def build_synthetic_corpus(out_dir, seed: int = 42) -> list[dict]:
    """Build the synthetic benchmark corpus under ``out_dir``; return records.

    Layout::

        out_dir/siren/<item_id>.wav     (label 1)
        out_dir/noise/<item_id>.wav     (label 0)

    Base clips: 3 siren sources per kind (wail/yelp/hi_lo) and 3 noise
    sources per kind (white/pink/brown), each a unique ``source_id``.
    Sources are split (stratified, test_frac=0.3) and every derived item
    inherits its siren/noise source's split.

    Per siren source: 1 clean 3 s clip, 5 SNR-mixed 3 s clips
    (SNR in [-5, 0, 5, 10, 15] dB), and 5 twelve-second streams with
    siren onsets at [0.0, 0.26, 0.52, 0.78, 1.04] s (SNR cycling through
    the mix list; in-stream noise level is continuous across the onset).
    Per noise source: 1 clean 3 s clip and 1 twelve-second noise stream.

    Mixing noise for derived siren items is drawn fresh per item (never a
    base noise clip reused across splits), so no waveform crosses the
    dev/test boundary. Deterministic for a given ``seed`` -- same seed
    reproduces identical file bytes (hence identical sha256 values).
    """
    out = Path(out_dir)
    (out / "siren").mkdir(parents=True, exist_ok=True)
    (out / "noise").mkdir(parents=True, exist_ok=True)

    siren_sources: list[str] = []
    noise_sources: list[str] = []
    labels: dict[str, int] = {}
    for kind in SIREN_KINDS:
        for i in range(_N_PER_SIREN_KIND):
            sid = f"synth_siren_{kind}_{i:03d}"
            siren_sources.append(sid)
            labels[sid] = 1
    for kind in NOISE_KINDS:
        for i in range(_N_PER_NOISE_KIND):
            sid = f"synth_noise_{kind}_{i:03d}"
            noise_sources.append(sid)
            labels[sid] = 0

    dev_ids, test_ids = split_sources(
        siren_sources + noise_sources, labels, seed=int(seed), test_frac=_TEST_FRAC
    )
    split_of = {sid: "dev" for sid in dev_ids}
    split_of.update({sid: "test" for sid in test_ids})

    records: list[dict] = []

    def add_record(
        *, audio, subdir, item_id, label, source_id, mode, snr_db,
        siren_type, noise_type, onset_s, duration_s,
    ) -> None:
        x = np.asarray(audio, dtype=np.float64).ravel()
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak > 0.95:  # uniform scale: preserves SNR exactly
            x = x * (0.95 / peak)
        rel_path = f"{subdir}/{item_id}.wav"
        sha = write_pcm16_wav(out / rel_path, x.astype(np.float32), SR)
        records.append({
            "item_id": item_id,
            "path": rel_path,
            "label": int(label),
            "split": split_of[source_id],
            "mode": mode,
            "snr_db": None if snr_db is None else float(snr_db),
            "siren_type": siren_type,
            "noise_type": noise_type,
            "onset_s": float(onset_s),
            "duration_s": float(duration_s),
            "source_id": source_id,
            "sha256": sha,
        })

    # --- siren sources: clean clip + SNR clips + streams -------------------
    for s_idx, source_id in enumerate(siren_sources):
        kind = SIREN_KINDS[s_idx // _N_PER_SIREN_KIND]
        base_rng = _rng_for(int(seed), 1000, s_idx)
        siren_clip = make_synthetic_siren(kind, _CLIP_S, SR, base_rng)

        add_record(
            audio=siren_clip, subdir="siren",
            item_id=f"{source_id}__clip_clean", label=1, source_id=source_id,
            mode="clip", snr_db=None, siren_type=kind, noise_type=None,
            onset_s=0.0, duration_s=_CLIP_S,
        )

        for snr_idx, snr in enumerate(SNR_MIXES_DB):
            noise_kind = NOISE_KINDS[(s_idx + snr_idx) % len(NOISE_KINDS)]
            noise = make_synthetic_noise(
                noise_kind, _CLIP_S, SR, _rng_for(int(seed), 2000, s_idx, snr_idx)
            )
            mixed = mix_at_snr(
                siren_clip, noise, snr, _rng_for(int(seed), 2100, s_idx, snr_idx)
            )
            tag = f"m{int(-snr)}" if snr < 0 else f"{int(snr)}"
            add_record(
                audio=mixed, subdir="siren",
                item_id=f"{source_id}__clip_snr{tag}db", label=1,
                source_id=source_id, mode="clip", snr_db=float(snr),
                siren_type=kind, noise_type=noise_kind,
                onset_s=0.0, duration_s=_CLIP_S,
            )

        for onset_idx, onset in enumerate(STREAM_ONSETS_S):
            snr = SNR_MIXES_DB[(s_idx + onset_idx) % len(SNR_MIXES_DB)]
            noise_kind = NOISE_KINDS[(s_idx + onset_idx + 1) % len(NOISE_KINDS)]
            noise_bed = make_synthetic_noise(
                noise_kind, _STREAM_S, SR,
                _rng_for(int(seed), 3000, s_idx, onset_idx),
            ).astype(np.float64)
            onset_n = int(round(onset * SR))
            remaining_s = (noise_bed.size - onset_n) / SR
            siren_seg = make_synthetic_siren(
                kind, remaining_s, SR,
                _rng_for(int(seed), 4000, s_idx, onset_idx),
            ).astype(np.float64)
            seg_noise = noise_bed[onset_n:onset_n + siren_seg.size]
            scale = _noise_scale(siren_seg, seg_noise, float(snr))
            stream = noise_bed * scale
            stream[onset_n:onset_n + siren_seg.size] += siren_seg
            tag = f"m{int(-snr)}" if snr < 0 else f"{int(snr)}"
            add_record(
                audio=stream.astype(np.float32), subdir="siren",
                item_id=f"{source_id}__stream_on{int(round(onset * 100)):03d}_snr{tag}db",
                label=1, source_id=source_id, mode="stream",
                snr_db=float(snr), siren_type=kind, noise_type=noise_kind,
                onset_s=float(onset), duration_s=_STREAM_S,
            )

    # --- noise sources: clean clip + noise stream --------------------------
    for n_idx, source_id in enumerate(noise_sources):
        kind = NOISE_KINDS[n_idx // _N_PER_NOISE_KIND]
        clip = make_synthetic_noise(
            kind, _CLIP_S, SR, _rng_for(int(seed), 5000, n_idx)
        )
        add_record(
            audio=clip, subdir="noise",
            item_id=f"{source_id}__clip_clean", label=0, source_id=source_id,
            mode="clip", snr_db=None, siren_type=None, noise_type=kind,
            onset_s=0.0, duration_s=_CLIP_S,
        )
        stream = make_synthetic_noise(
            kind, _STREAM_S, SR, _rng_for(int(seed), 6000, n_idx)
        )
        add_record(
            audio=stream, subdir="noise",
            item_id=f"{source_id}__noise_stream", label=0, source_id=source_id,
            mode="noise_stream", snr_db=None, siren_type=None,
            noise_type=kind, onset_s=0.0, duration_s=_STREAM_S,
        )

    return records


# ---------------------------------------------------------------------------
# Public-corpus builder
# ---------------------------------------------------------------------------

def _segment(audio: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return exactly ``n`` samples of ``audio``: random crop, else tiled."""
    x = np.asarray(audio, dtype=np.float64).ravel()
    if x.size == n:
        return x
    if x.size > n:
        start = int(rng.integers(0, x.size - n + 1))
        return x[start:start + n]
    return _prepare_segment(x, n, rng)


def _loop_with_crossfade(x: np.ndarray, n: int, fade_s: float = 0.01) -> np.ndarray:
    """Repeat ``x`` to exactly ``n`` samples with short crossfaded seams.

    Hard seams put a broadband click at every loop point, which a detector
    could falsely treat as an onset.  A 10 ms equal-power crossfade keeps the
    loop click-free.  The first ``x.size`` samples are the recording verbatim.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size >= n:
        return x[:n]
    if x.size == 0:
        return np.zeros(n, dtype=np.float64)
    fade = min(int(round(fade_s * SR)), x.size // 4)
    out = x.copy()
    while out.size < n:
        if fade >= 2 and out.size >= fade:
            ramp = np.linspace(0.0, 1.0, fade, endpoint=False)
            blended = out[-fade:] * (1.0 - ramp) + x[:fade] * ramp
            out = np.concatenate([out[:-fade], blended, x[fade:]])
        else:
            out = np.concatenate([out, x])
    return out[:n]


def _onset_aligned(siren: np.ndarray, n_siren: int) -> np.ndarray:
    """Return ``n_siren`` samples of ``siren`` beginning at sample 0.

    Real siren recordings start essentially at the tone (measured median
    leading silence 0.00 s over 25 sampled files), so a stream onset
    annotation is only honest if the siren segment starts at its own
    beginning.  A random crop would shift the true onset inside the segment
    and make the reported latency meaningless.

    Real siren files are often shorter than a stream (median 7.2 s after the
    leakage exclusion, streams are 8 s), so a short recording is looped
    with a crossfaded seam rather than zero-padded.  Zero padding would
    (a) make the measured SNR higher than the declared one — the declared
    SNR divides siren power by the padded length — and (b) leave the ML
    detector's 4.16 s vote window looking at silence at the end of the
    stream, penalising it for the corpus construction rather than the
    model.  Looping keeps the siren present throughout the post-onset
    region and the SNR exact.
    """
    return _loop_with_crossfade(siren, n_siren)


def _normalise_rms(x: np.ndarray, target: float = 0.1) -> np.ndarray:
    """Scale to a fixed RMS so mixing SNR is independent of recording level.

    Real siren and road-noise files arrive at very different levels (median
    AC RMS 0.17 vs 0.06 in this release), so an SNR specified against the raw
    recording level would vary per file.  Both sides are levelled before
    mixing; the uniform gain preserves the SNR that ``mix_at_snr`` then sets.
    """
    a = np.asarray(x, dtype=np.float64).ravel()
    if a.size == 0:
        return a
    rms = float(np.sqrt(np.mean(np.square(a))))
    if rms <= 0.0:
        return a
    return a * (float(target) / rms)


def _read_audio_any(path):
    """Return ``(audio, sr)`` via soundfile, falling back to scipy."""
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), always_2d=False)
        return data, int(sr)
    except ImportError:
        from scipy.io import wavfile

        sr, data = wavfile.read(str(path))
        return data, int(sr)


def _load_16k(path) -> np.ndarray | None:
    """Decode one file to 16 kHz mono float32, or ``None`` if unreadable/short."""
    try:
        audio, sr = _read_audio_any(path)
    except Exception as exc:  # noqa: BLE001 - unreadable file: warn and skip
        print(f"WARN: could not read {path}: {exc}", file=sys.stderr)
        return None
    x = resample_mono_16k(audio, sr)
    if x.size == 0:
        return None
    return _normalise_rms(x).astype(np.float32)


def build_public_corpus(
    siren_files,
    noise_files,
    out_dir,
    *,
    seed: int = 42,
    stream_s: float = PUBLIC_STREAM_S,
    onsets_s: Sequence[float] = PUBLIC_STREAM_ONSETS_S,
    snr_mixes_db: Sequence[float] = PUBLIC_SNR_MIXES_DB,
    max_siren_sources: int = PUBLIC_MAX_SIREN_SOURCES,
    max_noise_sources: int = PUBLIC_MAX_NOISE_SOURCES,
    streams_per_siren: int = PUBLIC_STREAMS_PER_SIREN,
) -> list[dict]:
    """Build clips, SNR mixes and streams from real siren/noise recordings.

    Layout mirrors :func:`build_synthetic_corpus` so the same benchmark,
    tuner and report run unchanged::

        out_dir/siren/<item_id>.wav
        out_dir/noise/<item_id>.wav

    Per siren source: 1 clean 3 s clip, one 3 s clip per SNR in
    ``snr_mixes_db``, and ``streams_per_siren`` ``stream_s``-long streams
    whose siren enters at consecutive values of ``onsets_s`` over a real
    road-noise bed.  Per noise source: 1 clean 3 s clip and 1 noise-only
    stream (used for the false-alarm rate).

    Source counts are capped (``max_siren_sources`` /
    ``max_noise_sources``) with a deterministic seeded sample, because the
    dev-only tuner grid re-scores every dev item ~2,000 times: the cap keeps
    tuning to minutes while still covering the whole SNR range and several
    onset phases.  The chosen counts are reported by the CLI.

    ``siren_files`` / ``noise_files`` must already be leakage-filtered by the
    caller (see :mod:`withoutml.leakage`); this function never reads the
    upstream manifest.

    Leakage safety: the dev/test split is assigned per *source id*, and every
    mixing bed is drawn from noise sources in the same split as the siren, so
    no waveform (siren or bed) crosses the dev/test boundary.  All mixing is
    seeded per item, so the build is deterministic.
    """
    out = Path(out_dir)
    (out / "siren").mkdir(parents=True, exist_ok=True)
    (out / "noise").mkdir(parents=True, exist_ok=True)

    siren_files = list(siren_files)
    noise_files = list(noise_files)
    if not siren_files or not noise_files:
        return []

    rng_master = np.random.default_rng(np.random.SeedSequence([int(seed), 7000]))
    if len(siren_files) > max_siren_sources:
        pick = rng_master.permutation(len(siren_files))[:max_siren_sources]
        siren_files = [siren_files[int(i)] for i in sorted(pick)]
    if len(noise_files) > max_noise_sources:
        pick = rng_master.permutation(len(noise_files))[:max_noise_sources]
        noise_files = [noise_files[int(i)] for i in sorted(pick)]

    stream_s = float(stream_s)
    n_stream = int(round(stream_s * SR))
    n_clip = int(round(_PUBLIC_CLIP_S * SR))

    siren_ids = [f"public_siren_{i:04d}" for i in range(len(siren_files))]
    noise_ids = [f"public_noise_{i:04d}" for i in range(len(noise_files))]

    labels: dict[str, int] = {}
    labels.update({sid: 1 for sid in siren_ids})
    labels.update({sid: 0 for sid in noise_ids})

    dev_ids, test_ids = split_sources(
        siren_ids + noise_ids, labels, seed=int(seed), test_frac=_TEST_FRAC
    )
    split_of = {sid: "dev" for sid in dev_ids}
    split_of.update({sid: "test" for sid in test_ids})

    # Decode every noise file once; each is reused as a bed for many streams.
    noise_audio: dict[str, np.ndarray] = {}
    for sid, path in zip(noise_ids, noise_files):
        x = _load_16k(path)
        if x is not None:
            noise_audio[sid] = x
    beds_by_split: dict[str, list[str]] = {"dev": [], "test": []}
    for sid in noise_ids:
        if sid in noise_audio:
            beds_by_split[split_of[sid]].append(sid)
    if not beds_by_split["dev"] or not beds_by_split["test"]:
        print(
            "WARN: public build needs noise sources in both splits; "
            f"dev={len(beds_by_split['dev'])} test={len(beds_by_split['test'])}",
            file=sys.stderr,
        )
        return []

    records: list[dict] = []

    def add(
        *, audio, subdir, item_id, label, source_id, mode, snr_db,
        onset_s, duration_s,
    ) -> None:
        x = np.asarray(audio, dtype=np.float64).ravel()
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak > 0.95:  # uniform scale: preserves SNR exactly
            x = x * (0.95 / peak)
        rel_path = f"{subdir}/{item_id}.wav"
        sha = write_pcm16_wav(out / rel_path, x.astype(np.float32), SR)
        records.append({
            "item_id": item_id,
            "path": rel_path,
            "label": int(label),
            "split": split_of[source_id],
            "mode": mode,
            "snr_db": None if snr_db is None else float(snr_db),
            "siren_type": "public" if label == 1 else None,
            "noise_type": "public" if label == 0 else None,
            "onset_s": float(onset_s),
            "duration_s": float(duration_s),
            "source_id": source_id,
            "sha256": sha,
        })

    def bed_for(split: str, key: int) -> np.ndarray:
        pool = beds_by_split[split]
        return noise_audio[pool[key % len(pool)]]

    # --- siren sources ------------------------------------------------------
    for s_idx, (source_id, path) in enumerate(zip(siren_ids, siren_files)):
        x = _load_16k(path)
        if x is None or x.size < n_clip:
            continue
        split = split_of[source_id]

        add(
            audio=x[:n_clip], subdir="siren", item_id=f"{source_id}__clip_clean",
            label=1, source_id=source_id, mode="clip", snr_db=None,
            onset_s=0.0, duration_s=_PUBLIC_CLIP_S,
        )

        for snr_idx, snr in enumerate(snr_mixes_db):
            bed = bed_for(split, s_idx + snr_idx)
            mixed = mix_at_snr(
                x[:n_clip], bed, float(snr),
                _rng_for(int(seed), 7100, s_idx, snr_idx),
            )
            tag = f"m{int(-snr)}" if snr < 0 else f"{int(snr)}"
            add(
                audio=mixed, subdir="siren",
                item_id=f"{source_id}__clip_snr{tag}db", label=1,
                source_id=source_id, mode="clip", snr_db=float(snr),
                onset_s=0.0, duration_s=_PUBLIC_CLIP_S,
            )

        for k in range(max(0, int(streams_per_siren))):
            onset = float(onsets_s[k % len(onsets_s)])
            onset_n = int(round(onset * SR))
            n_siren = n_stream - onset_n
            if n_siren <= 0:
                continue
            snr = float(snr_mixes_db[(s_idx + k) % len(snr_mixes_db)])
            bed = bed_for(split, s_idx + k + 1)
            bed_seg = _segment(
                bed, n_stream, _rng_for(int(seed), 7200, s_idx, k)
            )
            siren_seg = _onset_aligned(x, n_siren)
            scale = _noise_scale(
                siren_seg, bed_seg[onset_n:onset_n + n_siren], snr
            )
            stream = bed_seg * scale
            stream[onset_n:onset_n + n_siren] += siren_seg
            tag = f"m{int(-snr)}" if snr < 0 else f"{int(snr)}"
            add(
                audio=stream.astype(np.float32), subdir="siren",
                item_id=(
                    f"{source_id}__stream_on{int(round(onset * 100)):03d}"
                    f"_snr{tag}db"
                ),
                label=1, source_id=source_id, mode="stream", snr_db=snr,
                onset_s=onset, duration_s=stream_s,
            )

    # --- noise sources ------------------------------------------------------
    for n_idx, source_id in enumerate(noise_ids):
        x = noise_audio.get(source_id)
        if x is None or x.size < n_clip:
            continue
        add(
            audio=x[:n_clip], subdir="noise", item_id=f"{source_id}__clip_clean",
            label=0, source_id=source_id, mode="clip", snr_db=None,
            onset_s=0.0, duration_s=_PUBLIC_CLIP_S,
        )
        bed = _segment(x, n_stream, _rng_for(int(seed), 7300, n_idx))
        add(
            audio=bed.astype(np.float32), subdir="noise",
            item_id=f"{source_id}__noise_stream", label=0,
            source_id=source_id, mode="noise_stream", snr_db=None,
            onset_s=0.0, duration_s=stream_s,
        )

    return records
