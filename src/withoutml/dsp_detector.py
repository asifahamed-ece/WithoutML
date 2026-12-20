"""Host DSP siren detector: per-frame features and raw confidence (Task 5).

Scope is frame features + raw score only. Temporal logic (EMA,
hysteresis, sustain counters, F0-span gate) is Task 6;
:meth:`DspDetector._decide` is the single replacement point for it.

Design choices:
- Periodic Hann window, ``w[n] = 0.5 - 0.5*cos(2*pi*n/N)`` for
  ``n = 0..N-1`` (not ``np.hanning``, whose symmetric variant uses an
  ``N-1`` denominator and zeroes the last sample).
- No pre-emphasis: ``DspConfig.pre_emph`` is retained in the config
  (default 0.0, off) but deliberately not applied -- this extractor
  works on raw PCM, unlike the ML front-end.
- ``peak_hz`` is the frequency of the largest PSD bin among bins >= 1.
- Stream times are frame-end times, ``(start + frame_size) / sr``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "DspConfig",
    "FrameFeatures",
    "DetectionTrace",
    "extract_frame_features",
    "frame_features_stream",
    "DspDetector",
]


@dataclass
class DspConfig:
    sample_rate: int = 16000
    frame_size: int = 512
    hop_size: int = 160
    window: str = "hann"
    rms_min: float = 0.02
    band_low_hz: float = 300.0
    band_high_hz: float = 4000.0
    f0_min_hz: float = 300.0
    f0_max_hz: float = 1800.0
    harmonics: int = 4
    harm_ref: float = 4.5
    snr_ref: float = 25.0
    pre_emph: float = 0.0


@dataclass
class FrameFeatures:
    rms: float
    band_ratio: float
    noise_floor: float
    snr: float
    harmonic_score: float
    f0_hz: float
    raw_conf: float
    peak_hz: float


@dataclass(eq=False)
class DetectionTrace:
    times_s: np.ndarray
    scores: np.ndarray
    decisions: np.ndarray
    f0_hz: np.ndarray


def _periodic_hann(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=float)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * idx / float(n))


def _peak_psd(psd: np.ndarray) -> np.ndarray:
    """peak(bin) = max(psd[bin-1:bin+2]) with the index clipped at edges."""
    padded = np.pad(psd, 1, mode="edge")
    return np.maximum(np.maximum(padded[:-2], padded[1:-1]), padded[2:])


def extract_frame_features(
    frame: np.ndarray, cfg: DspConfig | None = None
) -> FrameFeatures:
    """Features for one mono frame of exactly ``cfg.frame_size`` samples."""
    if cfg is None:
        cfg = DspConfig()
    if str(cfg.window).lower() not in ("hann", "hanning"):
        raise ValueError(f"unsupported window {cfg.window!r}; only 'hann' is supported")
    if int(cfg.harmonics) < 1:
        raise ValueError("harmonics must be >= 1")

    x = np.asarray(frame, dtype=float)
    if x.ndim != 1:
        raise ValueError("frame must be a 1-D mono array")
    if x.size != cfg.frame_size:
        raise ValueError(
            f"frame length {x.size} != frame_size {cfg.frame_size}"
        )

    rms = float(np.sqrt(np.mean(x**2))) if x.size else 0.0
    # Raw PCM: cfg.pre_emph is intentionally not applied (see module docstring).
    windowed = x * _periodic_hann(cfg.frame_size)
    psd = np.abs(np.fft.rfft(windowed)) ** 2
    freqs = np.fft.rfftfreq(cfg.frame_size, d=1.0 / float(cfg.sample_rate))
    bin_hz = float(cfg.sample_rate) / float(cfg.frame_size)

    non_dc = psd[1:] if psd.size > 1 else np.empty(0, dtype=float)
    total_power = float(np.sum(non_dc)) if non_dc.size else 0.0
    if total_power > 0.0:
        band_mask = (freqs >= cfg.band_low_hz) & (freqs <= cfg.band_high_hz)
        band_mask[0] = False  # total power is over bins >= 1
        band_ratio = float(np.sum(psd[band_mask]) / total_power)
    else:
        band_ratio = 0.0

    noise_floor = float(np.percentile(non_dc, 20)) if non_dc.size else 0.0
    mean_psd = float(np.mean(non_dc)) if non_dc.size else 0.0
    peak_arr = _peak_psd(psd) if psd.size else np.empty(0, dtype=float)

    def peak_at(bin_value: float) -> float:
        idx = int(np.clip(int(round(float(bin_value))), 0, psd.size - 1))
        return float(peak_arr[idx])

    candidates = np.flatnonzero(
        (freqs >= cfg.f0_min_hz) & (freqs <= cfg.f0_max_hz)
    )
    if candidates.size == 0:
        raise ValueError("no candidate f0 bins in [f0_min_hz, f0_max_hz]")

    harmonics = int(cfg.harmonics)
    denom = harmonics * mean_psd
    best_score = -np.inf
    best_bin = int(candidates[0])
    for f0_bin in candidates:
        f0_bin = int(f0_bin)
        if denom > 0.0 and np.isfinite(denom):
            score = 0.0
            for h in range(1, harmonics + 1):
                score += peak_at(h * f0_bin) - peak_at((h + 0.5) * f0_bin)
            score /= denom
        else:
            score = 0.0
        if score > best_score:
            best_score = float(score)
            best_bin = f0_bin

    harmonic_score = float(best_score) if np.isfinite(best_score) else 0.0
    f0_hz = float(best_bin * bin_hz)
    peak_hz = (
        float(freqs[int(np.argmax(non_dc)) + 1]) if non_dc.size and psd.size > 1 else 0.0
    )
    snr = float(peak_at(best_bin) / noise_floor) if noise_floor > 0.0 else 0.0
    if not np.isfinite(snr):
        snr = 0.0

    harm_term = (
        float(np.clip(harmonic_score / cfg.harm_ref, 0.0, 1.0))
        if cfg.harm_ref > 0
        else 0.0
    )
    snr_term = (
        float(np.clip(snr / cfg.snr_ref, 0.0, 1.0)) if cfg.snr_ref > 0 else 0.0
    )
    band_term = float(np.clip((band_ratio - 0.35) / 0.20, 0.0, 1.0))
    raw_conf = 0.5 * harm_term + 0.3 * snr_term + 0.2 * band_term
    if rms < cfg.rms_min:
        raw_conf = 0.0
    raw_conf = float(np.clip(raw_conf, 0.0, 1.0))

    return FrameFeatures(
        rms=float(rms),
        band_ratio=float(band_ratio),
        noise_floor=float(noise_floor),
        snr=float(snr),
        harmonic_score=float(harmonic_score),
        f0_hz=float(f0_hz),
        raw_conf=float(raw_conf),
        peak_hz=float(peak_hz),
    )


def frame_features_stream(
    pcm: np.ndarray, cfg: DspConfig | None = None
) -> tuple[np.ndarray, list[FrameFeatures]]:
    """Frame ``pcm`` from sample 0 at ``cfg.hop_size``, last full frame only.

    Returns ``(times_s, features)`` where times are frame-end times
    ``(start + frame_size) / sample_rate``.
    """
    if cfg is None:
        cfg = DspConfig()
    x = np.asarray(pcm, dtype=float)
    if x.ndim != 1:
        raise ValueError("pcm must be a 1-D mono array")
    if x.size < cfg.frame_size:
        return np.empty(0, dtype=float), []
    starts = np.arange(0, x.size - cfg.frame_size + 1, cfg.hop_size)
    times_s = (starts.astype(float) + float(cfg.frame_size)) / float(cfg.sample_rate)
    features = [
        extract_frame_features(x[start : start + cfg.frame_size], cfg)
        for start in starts
    ]
    return times_s, features


class DspDetector:
    """Task 5 detector: raw per-frame confidence, placeholder decisions."""

    def __init__(self, cfg: DspConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else DspConfig()

    def _decide(self, features_list: list[FrameFeatures]) -> np.ndarray:
        """Task 6 replacement point (EMA/hysteresis/sustain/F0-span gate).

        Task 5 placeholder: ``raw_conf >= 0.5`` per frame.
        """
        return np.array(
            [feat.raw_conf >= 0.5 for feat in features_list], dtype=bool
        )

    def process_stream(self, pcm: np.ndarray, sr: int = 16000) -> DetectionTrace:
        """Run frame features over a mono stream at ``cfg.sample_rate``."""
        if sr != self.cfg.sample_rate:
            raise ValueError(
                f"sample rate mismatch: got {sr}, expected {self.cfg.sample_rate}"
            )
        times_s, features = frame_features_stream(pcm, self.cfg)
        scores = np.array([feat.raw_conf for feat in features], dtype=float)
        f0_hz = np.array([feat.f0_hz for feat in features], dtype=float)
        return DetectionTrace(
            times_s=np.asarray(times_s, dtype=float),
            scores=scores,
            decisions=self._decide(features),
            f0_hz=f0_hz,
        )
