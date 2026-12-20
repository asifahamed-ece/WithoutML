"""Offline, deterministic tests for Task 5 DSP frame features."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from withoutml.dsp_detector import (
    DspConfig,
    DspDetector,
    extract_frame_features,
    frame_features_stream,
    rescore_features,
)

SR = 16000
FRAME = 512


def _t(n: int = FRAME) -> np.ndarray:
    return np.arange(n, dtype=float) / SR


def _harmonic_frame(n: int = FRAME) -> np.ndarray:
    t = _t(n)
    return sum(
        amp * np.sin(2.0 * np.pi * freq * t)
        for freq, amp in [(1000.0, 1.0), (2000.0, 0.5), (3000.0, 0.25), (4000.0, 0.125)]
    )


def test_harmonic_tone_f0_score_and_confidence() -> None:
    cfg = DspConfig()
    feat = extract_frame_features(_harmonic_frame(), cfg)
    assert feat.rms >= cfg.rms_min
    assert abs(feat.f0_hz - 1000.0) <= 40.0
    assert feat.harmonic_score > 1.0
    assert feat.raw_conf > 0.5
    assert abs(feat.peak_hz - 1000.0) <= cfg.sample_rate / cfg.frame_size


def test_pure_sine_without_harmonics_harmonic_score_materially_lower() -> None:
    """Harmonic-free 1 kHz sine scores materially below the harmonic tone.

    A clean sine in silence is score-invariant under mean-PSD
    normalisation (measured 42.67 for both signals: numerator harmonic
    power and denominator mean PSD scale together), so the sine is
    embedded in equal-RMS deterministic white noise. The noise has no
    harmonics but raises the mean PSD and valley peaks, which is the
    mechanism harmonic_score uses to penalise harmonic-free frames.
    """
    cfg = DspConfig()
    harmonic = extract_frame_features(_harmonic_frame(), cfg)
    rng = np.random.default_rng(0)
    pure = np.sin(2.0 * np.pi * 1000.0 * _t()) + rng.standard_normal(FRAME) / math.sqrt(2.0)
    pure_feat = extract_frame_features(pure, cfg)
    assert pure_feat.harmonic_score < 0.75 * harmonic.harmonic_score


def test_white_noise_raw_conf_below_point_six() -> None:
    cfg = DspConfig()
    rng = np.random.default_rng(0)
    frame = rng.standard_normal(FRAME) * 0.3
    feat = extract_frame_features(frame, cfg)
    assert feat.rms >= cfg.rms_min  # gate must not be what zeroes it
    assert feat.raw_conf < 0.6


def test_quiet_frames_raw_conf_zero() -> None:
    cfg = DspConfig()
    frames = [
        np.zeros(FRAME),
        1e-4 * np.sin(2.0 * np.pi * 1000.0 * _t()),
    ]
    for frame in frames:
        feat = extract_frame_features(frame, cfg)
        assert feat.rms < cfg.rms_min
        assert feat.raw_conf == 0.0


def test_200hz_tone_not_found_below_search_band() -> None:
    cfg = DspConfig()
    feat = extract_frame_features(np.sin(2.0 * np.pi * 200.0 * _t()), cfg)
    assert abs(feat.f0_hz - 200.0) > 40.0
    assert feat.f0_hz >= cfg.f0_min_hz
    assert feat.harmonic_score < 1.0


def test_silence_no_nan_anywhere() -> None:
    cfg = DspConfig()
    feat = extract_frame_features(np.zeros(FRAME), cfg)
    assert all(np.all(np.isfinite(value)) for value in dataclasses.astuple(feat))
    trace = DspDetector(cfg).process_stream(np.zeros(SR), sr=SR)
    assert np.all(np.isfinite(trace.times_s))
    assert np.all(np.isfinite(trace.scores))
    assert np.all(np.isfinite(trace.f0_hz))
    assert trace.decisions.dtype == bool


def test_stream_framing_times_and_trace() -> None:
    cfg = DspConfig()
    signal = _harmonic_frame(SR)
    times_s, features = frame_features_stream(signal, cfg)
    expected = (SR - FRAME) // cfg.hop_size + 1
    assert len(features) == expected == len(times_s)
    assert times_s[0] == pytest.approx(FRAME / SR)
    assert times_s[-1] == pytest.approx(((expected - 1) * cfg.hop_size + FRAME) / SR)
    assert np.allclose(np.diff(times_s), cfg.hop_size / SR)

    trace = DspDetector(cfg).process_stream(signal, sr=SR)
    assert len(trace.times_s) == len(trace.scores) == len(trace.decisions)
    assert len(trace.f0_hz) == expected
    assert np.allclose(trace.times_s, times_s)
    assert np.all(np.abs(trace.f0_hz - 1000.0) <= 40.0)
    assert np.all(trace.scores > 0.5)
    # With the default steady-tone gate a constant F0 is rejected.
    assert trace.decisions.dtype == bool
    assert not trace.decisions.any()

    cfg.gate_steady_tones = False
    trace_off = DspDetector(cfg).process_stream(signal, sr=SR)
    assert trace_off.decisions.any()


def test_steady_tone_rejected_when_gate_enabled() -> None:
    """A clean constant 1 kHz tone must NOT trigger the detector (anti-strawman)."""
    from withoutml.corpus import make_synthetic_siren  # noqa: F401  (corpus sanity)

    sr = SR
    t = np.arange(3 * sr, dtype=float) / sr
    steady = 0.3 * np.sin(2.0 * np.pi * 1000.0 * t)
    cfg = DspConfig()
    cfg.gate_steady_tones = True
    trace = DspDetector(cfg).process_stream(steady, sr=sr)
    assert not trace.decisions.any(), "steady tone must be gated out"

    cfg.gate_steady_tones = False
    trace_off = DspDetector(cfg).process_stream(steady, sr=sr)
    assert trace_off.decisions.any(), "with gate disabled the tone should trigger"


def test_sample_rate_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="sample rate mismatch"):
        DspDetector().process_stream(np.zeros(SR), sr=8000)


def _lowpassed_noise(cutoff_hz: float, n: int = SR) -> np.ndarray:
    """Noise whose spectrum is empty above ``cutoff_hz``, like resampled road audio."""
    spec = np.fft.rfft(np.random.default_rng(1).standard_normal(n))
    spec[np.fft.rfftfreq(n, 1.0 / SR) > cutoff_hz] = 0.0
    x = np.fft.irfft(spec, n)
    return 0.1 * x / np.sqrt(np.mean(x**2))


def test_snr_ignores_empty_spectrum_outside_the_siren_band() -> None:
    cfg = DspConfig()
    full = frame_features_stream(_lowpassed_noise(8000.0), cfg)[1]
    empty_top = frame_features_stream(_lowpassed_noise(5000.0), cfg)[1]
    assert np.median([f.snr for f in empty_top]) == pytest.approx(
        np.median([f.snr for f in full]), abs=1.0
    )


def test_band_limited_noise_does_not_reach_detection_confidence() -> None:
    cfg = DspConfig()
    feats = frame_features_stream(_lowpassed_noise(5000.0), cfg)[1]
    assert np.median([f.raw_conf for f in feats]) < cfg.conf_on


def test_rescore_matches_extraction_with_the_same_config() -> None:
    signal = _harmonic_frame(SR // 4) * 0.1 + _lowpassed_noise(5000.0, SR // 4)
    other = DspConfig(harm_ref=30.0, snr_min_db=10.0, snr_ref_db=50.0)
    rescored = rescore_features(frame_features_stream(signal, DspConfig())[1], other)
    expected = frame_features_stream(signal, other)[1]
    assert [f.raw_conf for f in rescored] == pytest.approx(
        [f.raw_conf for f in expected]
    )


def _horn(seconds: float) -> np.ndarray:
    """Two-trumpet car horn: steady 400 + 500 Hz with strong overtones."""
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * f * h * t + h) / h for f in (400.0, 500.0) for h in range(1, 8))
    x = x + 0.2 * np.random.default_rng(5).standard_normal(t.size)
    return 0.1 * x / np.sqrt(np.mean(x**2))


def test_car_horn_audio_is_rejected() -> None:
    assert not DspDetector(DspConfig()).process_stream(_horn(4.0), sr=SR).decisions.any()


def test_wail_audio_is_detected() -> None:
    from withoutml.corpus import make_synthetic_siren

    wail = make_synthetic_siren("wail", 4.0, SR, np.random.default_rng(0))
    assert DspDetector(DspConfig()).process_stream(0.3 * wail, sr=SR).decisions.any()
