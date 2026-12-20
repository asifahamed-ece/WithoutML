"""Parity tests for the host ML detector against pinned upstream vectors.

MFCC/config/vote tests need only numpy; TFLite prediction tests skip
cleanly when tensorflow is unavailable.
"""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

import numpy as np
import pytest

# Silence TF logs before anything imports tensorflow (MlDetector also
# sets this, but keep test collection quiet too).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from withoutml.ml_detector import (  # noqa: E402
    CONF_THRESHOLD,
    N_SAMPLES,
    RMS_THRESHOLD,
    VOTE_THRESH,
    VOTE_WINDOWS,
    MlDetector,
    VoteState,
    dequantize_output,
    extract_mfcc_block,
    quantize_mfcc,
)
from withoutml.paths import UPSTREAM_DIR  # noqa: E402
from withoutml.upstream_config import (  # noqa: E402
    load_mel_tables,
    load_upstream_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_VECTORS_PATH = UPSTREAM_DIR / "Rescue_Pulse_PIO" / "src" / "test_vectors.h"


def _load_parse_helper():
    path = REPO_ROOT / "scripts" / "parse_c_header_array.py"
    spec = importlib.util.spec_from_file_location("parse_c_header_array", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parse_helper = _load_parse_helper()


@pytest.fixture(scope="module")
def cfg():
    return load_upstream_config()


@pytest.fixture(scope="module")
def vectors():
    if not TEST_VECTORS_PATH.is_file():
        pytest.skip(f"upstream test vectors not downloaded: {TEST_VECTORS_PATH}")
    text = TEST_VECTORS_PATH.read_text(encoding="utf-8")

    def define_int(name: str) -> int:
        match = re.search(rf"#define\s+{name}\s+(-?\d+)", text)
        assert match is not None, f"#define {name} missing"
        return int(match.group(1))

    return {
        "text": text,
        "siren_pcm": parse_helper.parse_int_array(text, "tv_siren_pcm", np.int16),
        "siren_mfcc": parse_helper.parse_float_array(
            text, "tv_siren_mfcc"
        ).reshape(64, 13),
        "noise_pcm": parse_helper.parse_int_array(text, "tv_noise_pcm", np.int16),
        "noise_mfcc": parse_helper.parse_float_array(
            text, "tv_noise_mfcc"
        ).reshape(64, 13),
        "siren_class": define_int("TV_SIREN_CLASS"),
        "noise_class": define_int("TV_NOISE_CLASS"),
    }


@pytest.fixture(scope="module")
def detector(cfg):
    try:
        return MlDetector(config=cfg)
    except Exception as exc:  # ImportError/OSError when TF unavailable
        pytest.skip(f"tensorflow/TFLite unavailable, skipping ML tests: {exc}")


# ---------------------------------------------------------------------------
# scripts/parse_c_header_array.py
# ---------------------------------------------------------------------------


def test_parse_float_array_handles_scientific_and_trailing_comma() -> None:
    text = "static const float a[4] = {\n 1.5e-02f, -2.0F,\n 3, 4.25f,\n};\n"
    arr = parse_helper.parse_float_array(text, "a")
    assert arr.shape == (4,)
    np.testing.assert_allclose(arr, [0.015, -2.0, 3.0, 4.25])


def test_parse_int_array_handles_negative_and_dtype() -> None:
    text = "static const int16_t b[3] = {-8112, 0x10, 42,};"
    arr = parse_helper.parse_int_array(text, "b", np.int16)
    assert arr.dtype == np.int16
    np.testing.assert_array_equal(arr, [-8112, 16, 42])


def test_parse_missing_array_raises() -> None:
    with pytest.raises(ValueError):
        parse_helper.parse_float_array("static const float a[1]={1};", "nope")


def test_test_vector_shapes(vectors) -> None:
    assert vectors["siren_pcm"].shape == (N_SAMPLES,)
    assert vectors["noise_pcm"].shape == (N_SAMPLES,)
    assert vectors["siren_mfcc"].shape == (64, 13)
    assert vectors["noise_mfcc"].shape == (64, 13)
    assert vectors["siren_class"] == 1
    assert vectors["noise_class"] == 0


# ---------------------------------------------------------------------------
# upstream_config / mel tables
# ---------------------------------------------------------------------------


def test_upstream_config_values(cfg) -> None:
    assert cfg.sr == 16000
    assert cfg.n_fft == 512
    assert cfg.hop == 256
    assert cfg.n_mfcc == 13
    assert cfg.n_mels == 40
    assert cfg.fmin == 20
    assert cfg.fmax == 8000
    assert cfg.n_win == 64
    assert cfg.pre_emph == pytest.approx(0.97)
    assert cfg.mu.shape == (13,)
    assert cfg.std.shape == (13,)
    assert cfg.mu[0] == pytest.approx(-100.882492, rel=1e-5)
    assert cfg.std[0] == pytest.approx(63.787781, rel=1e-5)
    # Known committed quantization parameters.
    assert cfg.in_scale == pytest.approx(0.05951277166604996, rel=1e-12)
    assert cfg.in_zp == 1
    assert cfg.out_scale == pytest.approx(0.00390625, rel=1e-12)
    assert cfg.out_zp == -128


def test_mel_tables_shapes_and_values() -> None:
    tables = load_mel_tables()
    assert tables["g_ham"].shape == (512,)
    assert tables["g_mel_fb"].shape == (40, 257)
    assert tables["g_dct"].shape == (13, 40)
    # Periodic (not symmetric) Hamming: 0.08 at edges, 1.0 at centre.
    assert tables["g_ham"][0] == pytest.approx(0.08, abs=1e-6)
    assert tables["g_ham"][256] == pytest.approx(1.0, abs=1e-6)
    # Orthonormal DCT first row is the constant 1/sqrt(40).
    assert tables["g_dct"][0, 0] == pytest.approx(1.0 / np.sqrt(40), rel=1e-6)
    np.testing.assert_allclose(
        tables["g_dct"][0], 1.0 / np.sqrt(40), rtol=1e-6
    )


# ---------------------------------------------------------------------------
# MFCC parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pcm_key,mfcc_key",
    [("siren_pcm", "siren_mfcc"), ("noise_pcm", "noise_mfcc")],
)
def test_mfcc_parity(vectors, cfg, pcm_key, mfcc_key) -> None:
    mfcc = extract_mfcc_block(vectors[pcm_key], cfg=cfg)
    assert mfcc.shape == (64, 13)
    ref = vectors[mfcc_key]
    rel_l2 = float(np.linalg.norm(mfcc - ref) / np.linalg.norm(ref))
    assert rel_l2 < 0.01, f"relative L2 {rel_l2:.6g} >= 0.01"


def test_mfcc_float_input_matches_int16(vectors, cfg) -> None:
    pcm_float = vectors["siren_pcm"].astype(np.float64) / 32768.0
    from_int = extract_mfcc_block(vectors["siren_pcm"], cfg=cfg)
    from_float = extract_mfcc_block(pcm_float.astype(np.float32), cfg=cfg)
    np.testing.assert_allclose(from_float, from_int, rtol=0, atol=1e-4)


def test_mfcc_rejects_wrong_length() -> None:
    with pytest.raises(ValueError):
        extract_mfcc_block(np.zeros(100, dtype=np.int16))


# ---------------------------------------------------------------------------
# Quantization helpers
# ---------------------------------------------------------------------------


def test_quantize_mfcc_at_mean_is_zero_point(cfg) -> None:
    mfcc = np.tile(cfg.mu, (64, 1))  # z == 0 everywhere
    q = quantize_mfcc(mfcc, cfg=cfg)
    assert q.shape == (64, 13)
    assert q.dtype == np.int8
    assert np.all(q == cfg.in_zp)


def test_quantize_mfcc_rounds_and_clips(cfg) -> None:
    mfcc = np.tile(cfg.mu, (64, 1))
    mfcc[0, 0] = cfg.mu[0] + cfg.std[0] * cfg.in_scale * 2.6  # -> +3 (rounded)
    mfcc[0, 1] = cfg.mu[1] + cfg.std[1] * 1e6  # clips to 127
    mfcc[0, 2] = cfg.mu[2] - cfg.std[2] * 1e6  # clips to -128
    q = quantize_mfcc(mfcc, cfg=cfg)
    assert int(q[0, 0]) == cfg.in_zp + 3
    assert int(q[0, 1]) == 127
    assert int(q[0, 2]) == -128


def test_dequantize_output(cfg) -> None:
    out = dequantize_output(np.array([-128, 127], dtype=np.int8), cfg=cfg)
    assert out.shape == (2,)
    assert out[0] == pytest.approx(0.0)
    assert out[1] == pytest.approx(255 * 0.00390625)


# ---------------------------------------------------------------------------
# TFLite predictions (skipped without tensorflow)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pcm_key,class_key",
    [("siren_pcm", "siren_class"), ("noise_pcm", "noise_class")],
)
def test_ml_predicted_class(detector, vectors, pcm_key, class_key) -> None:
    pred, probs, confidence = detector.score_block(vectors[pcm_key])
    assert probs.shape == (2,)
    assert pred == vectors[class_key]
    assert pred == int(np.argmax(probs))
    assert confidence == pytest.approx(float(probs[pred]))


def test_ml_raw_scores(detector, vectors) -> None:
    probs = detector.raw_scores(vectors["siren_pcm"])
    assert probs.shape == (2,)
    assert probs[1] > probs[0]


def test_process_stream_siren_fires_at_fourth_block(detector, vectors) -> None:
    stream = np.tile(vectors["siren_pcm"], 4)
    trace = detector.process_stream(stream)
    assert trace.scores.shape == (4,)
    assert trace.raw_decisions.shape == (4,)
    assert np.all(trace.raw_decisions)
    assert trace.decisions.tolist() == [False, False, False, True]
    # End-of-block times: 4th decision lands at 4 * 16640 / 16000 s.
    assert trace.times_s[-1] == pytest.approx(4 * N_SAMPLES / 16000)
    assert trace.f0_hz is None


def test_process_stream_noise_never_fires(detector, vectors) -> None:
    stream = np.tile(vectors["noise_pcm"], 4)
    trace = detector.process_stream(stream)
    assert trace.decisions.tolist() == [False, False, False, False]


def test_process_stream_drops_partial_final_block(detector, vectors) -> None:
    stream = np.concatenate([vectors["siren_pcm"], np.zeros(100, np.int16)])
    trace = detector.process_stream(stream)
    assert trace.scores.shape == (1,)


def test_process_stream_rejects_wrong_sr(detector, vectors) -> None:
    with pytest.raises(ValueError):
        detector.process_stream(vectors["siren_pcm"], sr=8000)


# ---------------------------------------------------------------------------
# VoteState
# ---------------------------------------------------------------------------

LOUD = 0.1
QUIET = 0.001


def test_vote_constants() -> None:
    assert RMS_THRESHOLD == 0.02
    assert CONF_THRESHOLD == 0.75
    assert VOTE_WINDOWS == 4
    assert VOTE_THRESH == 3


def test_vote_3_of_4_fires() -> None:
    state = VoteState()
    assert state.update(1, 0.9, LOUD) is False
    assert state.update(1, 0.9, LOUD) is False
    assert state.update(1, 0.9, LOUD) is False
    assert state.update(0, 0.9, LOUD) is True
    # Counters reset after the decision boundary.
    assert state.vote_count == 0
    assert state.vote_siren == 0
    assert state.last_vote_siren == 3
    assert state.is_decision_point


def test_vote_2_of_4_does_not_fire() -> None:
    state = VoteState()
    state.update(1, 0.9, LOUD)
    state.update(1, 0.9, LOUD)
    state.update(0, 0.9, LOUD)
    # Boundary reached, but only 2 siren votes -> no fire.
    assert state.update(0, 0.9, LOUD) is False
    assert state.is_decision_point
    assert state.last_decision is False
    assert state.vote_count == 0


def test_vote_confidence_0749_does_not_count() -> None:
    state = VoteState()
    for _ in range(3):
        state.update(1, 0.749, LOUD)
    assert state.vote_siren == 0
    assert state.vote_count == 3
    assert state.update(1, 0.9, LOUD) is False  # only 1 siren vote in window


def test_vote_confidence_exactly_075_counts() -> None:
    state = VoteState()
    for _ in range(3):
        state.update(1, 0.75, LOUD)
    assert state.vote_siren == 3
    assert state.update(0, 0.9, LOUD) is True


def test_vote_quiet_reset() -> None:
    state = VoteState()
    state.update(1, 0.9, LOUD)
    state.update(1, 0.9, LOUD)
    state.update(1, 0.9, LOUD)
    # Quiet block resets counters and does not itself count.
    assert state.update(1, 0.9, QUIET) is False
    assert state.vote_count == 0
    assert state.vote_siren == 0
    # One loud siren after the quiet block must not fire (old votes gone,
    # window not yet complete).
    assert state.update(1, 0.9, LOUD) is False
    assert state.vote_count == 1
    # Three more loud sirens complete a fresh 4-window and fire.
    assert state.update(1, 0.9, LOUD) is False
    assert state.update(1, 0.9, LOUD) is False
    assert state.update(1, 0.9, LOUD) is True


def test_vote_rms_at_threshold_counts() -> None:
    state = VoteState()
    state.update(1, 0.9, RMS_THRESHOLD)  # gate is strict <
    assert state.vote_count == 1
    assert state.vote_siren == 1
