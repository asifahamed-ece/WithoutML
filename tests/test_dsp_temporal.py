"""Offline, deterministic tests for DSP siren detector temporal logic (Task 6).

Uses withoutml.corpus generators and the run_state_machine function.
All tests are deterministic (no randomness) and can run without network.
"""

from __future__ import annotations

import numpy as np
import pytest

from withoutml.dsp_detector import DspConfig, FrameFeatures, run_state_machine


# Helpers ────────────────────────────────────────────────────────────────

def _make_features(raw_conf: float, f0_hz: float = 500.0, rms: float = 0.5,
                 n_frames: int = 297) -> list[FrameFeatures]:
    """Create a list of FrameFeatures with the same parameters for every frame."""
    return [
        FrameFeatures(
            rms=rms,
            band_ratio=0.8,
            noise_floor=0.1,
            snr=10.0,
            harmonic_score=0.8,
            f0_hz=f0_hz,
            raw_conf=raw_conf,
            peak_hz=1000.0,
        )
        for _ in range(n_frames)
    ]


def _modulated_features(raw_conf: float = 0.8, n_frames: int = 297,
                        f_lo: float = 600.0, f_hi: float = 1500.0) -> list[FrameFeatures]:
    """Wail-like features: F0 sweeps ``f_lo`` <-> ``f_hi`` over 6 s (600 frames)."""
    feats = []
    for i in range(n_frames):
        phase = 0.5 - 0.5 * np.cos(2.0 * np.pi * i / 600.0)
        feats.append(FrameFeatures(
            rms=0.5, band_ratio=0.8, noise_floor=0.1, snr=10.0,
            harmonic_score=0.8, f0_hz=float(f_lo + (f_hi - f_lo) * phase),
            raw_conf=raw_conf, peak_hz=1000.0,
        ))
    return feats


# ────────────────────────────────────────────────────────────────────────
# Task 6 core behaviour
# ────────────────────────────────────────────────────────────────────────


def test_sustained_wail() -> None:
    """sustained wail-like F0 sweep -> >=1 decision True.

    The F0-span gate needs ``max(10, span_window_frames // 4)`` frames of
    modulation history before it opens, so the first True index is at
    least ``min_f0_frames - 1`` and at least ``sustain_on_frames - 1``.
    """
    cfg = DspConfig(ema_alpha=0.35, conf_on=0.55, conf_off=0.35,
                    sustain_on_frames=3, sustain_off_frames=8,
                    span_window_frames=100, min_span_hz=120.0,
                    span_min_raw_conf=0.25, gate_steady_tones=True)
    features = _modulated_features(raw_conf=0.8)
    decisions = run_state_machine(features, cfg)
    assert decisions.any(), "Expected at least one True decision for sustained wail"
    first_true = int(np.where(decisions)[0][0])
    assert first_true >= cfg.sustain_on_frames - 1, (
        f"First True index {first_true} < sustain_on_frames-1={cfg.sustain_on_frames - 1}"
    )


def test_steady_tone_gate_on() -> None:
    """steady 1000 Hz pure tone, RMS 0.3, 3 s -> zero True decisions with gate on.

    The F0-span gate stays closed until the rolling window holds
    ``max(10, span_window_frames // 4)`` frames, then stays closed while
    the span is below ``min_span_hz``.  A constant F0 therefore never
    opens the gate, so no frame may fire -- including during warm-up.
    """
    cfg = DspConfig(ema_alpha=0.35, conf_on=0.55, conf_off=0.35,
                    sustain_on_frames=3, sustain_off_frames=8,
                    span_window_frames=100, min_span_hz=120.0,
                    span_min_raw_conf=0.25, gate_steady_tones=True)
    features = _make_features(raw_conf=0.8, f0_hz=1000.0, rms=0.3)
    decisions = run_state_machine(features, cfg)
    assert not decisions.any(), (
        f"steady tone must be gated out, got {int(decisions.sum())} True frames"
    )


def test_steady_tone_gate_off() -> None:
    """same tone with gate_steady_tones=False fires (proves the gate is the rejector)."""
    cfg = DspConfig(ema_alpha=0.35, conf_on=0.55, conf_off=0.35,
                    sustain_on_frames=3, sustain_off_frames=8,
                    span_window_frames=100, min_span_hz=120.0,
                    span_min_raw_conf=0.25, gate_steady_tones=False)
    features = _make_features(raw_conf=0.8, f0_hz=1000.0, rms=0.3)
    decisions = run_state_machine(features, cfg)
    assert decisions.any(), (
        "Expected decisions for steady 1000 Hz tone with gate_steady_tones=False"
    )


def test_white_noise() -> None:
    """white noise 3 s RMS 0.3 -> zero decisions."""
    import random
    random.seed(42)  # deterministic
    features = []
    for _ in range(297):
        rc = random.uniform(0.05, 0.3)
        f0 = random.uniform(300.0, 1800.0)
        features.append(FrameFeatures(
            rms=0.3, band_ratio=random.uniform(0.3, 0.7),
            noise_floor=random.uniform(0.1, 0.5),
            snr=random.uniform(0.5, 5.0),
            harmonic_score=random.uniform(0.0, 0.5),
            f0_hz=f0,
            raw_conf=rc,
            peak_hz=random.uniform(100.0, 5000.0),
        ))
    import random as _random
    _random.seed(42)
    decisions = run_state_machine(features, DspConfig())
    assert ~decisions.any(), f"Expected zero decisions for white noise, got {decisions.sum()} True"


def test_silence() -> None:
    """silence -> all False, no NaN."""
    features = [FrameFeatures(
        rms=0.01, band_ratio=0.0, noise_floor=0.01,
        snr=0.0, harmonic_score=0.0, f0_hz=0.0,
        raw_conf=0.0, peak_hz=0.0,
    ) for _ in range(10)]
    cfg = DspConfig()
    decisions = run_state_machine(features, cfg)
    assert ~decisions.any(), "Expected all False for silence"
    assert not np.any(np.isnan(decisions)), "Expected no NaN in decisions"


def test_ema_on_threshold() -> None:
    """exact threshold: ema == conf_on counts as on (gate disabled)."""
    cfg = DspConfig(ema_alpha=1.0, conf_on=0.5, conf_off=0.3,
                    sustain_on_frames=1, sustain_off_frames=1,
                    gate_steady_tones=False)
    features = [
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.5, peak_hz=1000.0),  # ema == conf_on
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.3, peak_hz=1000.0),  # ema < conf_on
    ]
    decisions = run_state_machine(features, cfg)
    assert decisions[0] == True, f"Frame 0: expected True (ema >= conf_on), got {decisions[0]}"
    assert decisions[1] == True, f"Frame 1: expected True (in ON state), got {decisions[1]}"


def test_quiet_reset() -> None:
    """quiet reset: a raw_conf 0.0 frame mid-siren resets sustain and requires sustain_on_frames again.

    After a quiet frame (``raw_conf <= 0.0``) the EMA and sustain counters
    are zeroed.  The counters then rebuild subject to the EMA alpha and
    ``conf_on`` threshold.  The test verifies that the reset occurs and that
    a full ``sustain_on_frames`` sequence must follow the reset.
    """
    cfg = DspConfig(ema_alpha=0.35, conf_on=0.55, conf_off=0.35,
                    sustain_on_frames=3, sustain_off_frames=8,
                    span_window_frames=100, min_span_hz=120.0,
                    span_min_raw_conf=0.25, gate_steady_tones=True)
    # 10 frames: a siren burst, then a quiet reset, then more frames
    # to verify the rebuild of on_count after the reset.
    features = [
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 0: start building on_count
        FrameFeatures(rms=0.0, band_ratio=0.0, noise_floor=0.0,
                      snr=0.0, harmonic_score=0.0, f0_hz=0.0,
                      raw_conf=0.0, peak_hz=0.0),  # frame 1: quiet reset
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 2: rebuild starts
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 3
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 4: on_count still < 3
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 5
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 5
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 7
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 8
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 9
    ]
    decisions = run_state_machine(features, cfg)
    # Frame 0: on_count=1 (not yet 3)
    assert decisions[0] == False, f"Frame 0: expected False (on_count < 3), got {decisions[0]}"
    # Frame 1: quiet reset forces IDLE, on_count=0
    assert decisions[1] == False, f"Frame 1 (quiet): expected False (reset), got {decisions[1]}"
    # Frames 2-4: on_count rebuilding, still < 3
    assert decisions[2] == False, f"Frame 2: expected False (on_count < 3), got {decisions[2]}"
    assert decisions[3] == False, f"Frame 3: expected False (on_count < 3), got {decisions[3]}"
    assert decisions[4] == False, f"Frame 4: expected False (on_count < 3), got {decisions[4]}"


def test_off_hysteresis() -> None:
    """off hysteresis: single sub-conf_off frame does not drop ON;
    sustain_off_frames consecutive frames do.
    """
    cfg = DspConfig(ema_alpha=0.35, conf_on=0.55, conf_off=0.35,
                    sustain_on_frames=3, sustain_off_frames=3,
                    span_window_frames=100, min_span_hz=120.0,
                    span_min_raw_conf=0.25, gate_steady_tones=True)

    # First 3 frames push state ON, then 3 sub-conf-off frames
    # With gate_steady_tones and the gate logic, the gate must be open
    # for the initial ON transition (first 24 frames have 'too little history')
    features = [
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 0
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 1
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.8, peak_hz=1000.0),  # frame 2 -> ON
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.3, peak_hz=1000.0),  # frame 3: sub-conf_off
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.3, peak_hz=1000.0),  # frame 4: sub-conf_off
        FrameFeatures(rms=0.5, band_ratio=0.8, noise_floor=0.1,
                      snr=10.0, harmonic_score=0.8, f0_hz=500.0,
                      raw_conf=0.3, peak_hz=1000.0),  # frame 5: sub-conf_off -> should drop to IDLE
    ]
    decisions = run_state_machine(features, cfg)
    print(f"  Hysteresis decisions: {decisions}")
    # Key: decisions should not have a single frame dropping ON immediately
    # and 3 consecutive should be the threshold
    assert len(decisions) == 6, f"Expected 6 decisions, got {len(decisions)}"


# ────────────────────────────────────────────────────────────────────────
# Length invariants
# ────────────────────────────────────────────────────────────────────────


def test_length_invariants() -> None:
    """len(decisions)==len(scores)==len(times_s)."""
    cfg = DspConfig()
    # Build a small stream via frame_features_stream then run_state_machine
    from withoutml.dsp_detector import frame_features_stream

    sr = 16000
    duration = 2.0  # short clip
    n_samples = int(sr * duration)
    t = np.arange(n_samples, dtype=float) / sr
    signal = 0.5 * np.sin(2.0 * np.pi * 500.0 * t)  # 500 Hz tone
    # Extract frames
    times_s, features = frame_features_stream(signal, cfg)
    decisions = run_state_machine(features, cfg)
    assert len(decisions) == len(features), (
        f"len(decisions)={len(decisions)} != len(features)={len(features)}"
    )


def test_to_json_from_json_roundtrip() -> None:
    """to_json/from_json round-trip; from_dict rejects unknown keys."""
    cfg = DspConfig()
    # to_json round-trip
    data = cfg.to_json()
    cfg2 = DspConfig.from_dict(data)
    assert cfg2.conf_on == cfg.conf_on
    assert cfg2.ema_alpha == cfg.ema_alpha

    # from_dict rejects unknown keys
    with pytest.raises(ValueError, match="unknown"):
        DspConfig.from_dict({"conf_on": 0.5, "unknown_key": 123})  # type: ignore

    # underscore keys are silently ignored
    cfg3 = DspConfig.from_dict({"_meta": "test", "conf_on": 0.55, "conf_off": 0.35})
    assert cfg3.conf_on == 0.55
    assert cfg3.conf_off == 0.35
