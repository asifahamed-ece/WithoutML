"""Host-side replica of the RescuePulse INT8 CNN siren classifier.

The MFCC front-end replicates upstream ``mfcc.c`` numerically in numpy:
full-block pre-emphasis, 64 frames of 512 samples hopped by 256, the
committed periodic Hamming table (``g_ham``, *not* ``np.hamming``),
unnormalised ``|rFFT|**2`` power (DC/Nyquist have zero imaginary part, so
their power is purely real-squared, as special-cased in C), Mel energies
via ``g_mel_fb``, ``10*log10`` with a ``1e-10`` floor and a block-wide
``max - 80`` dB floor, and the orthonormal DCT via ``g_dct``.

Voting/streaming replicates upstream ``main.c``: an AC-RMS gate resets
the vote counters *before* a block can count toward a decision; a block
votes siren only when ``pred == 1`` and ``confidence >= 0.75``; a decision
is taken only at the 4-block boundary and fires when at least 3 of the
4 blocks voted siren, after which the counters reset.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# Suppress TensorFlow's noisy C++ logs. Must be set before tensorflow is
# imported (which happens lazily inside MlDetector, so MFCC-only use of
# this module never requires tensorflow at all).
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np

try:
    from .paths import UPSTREAM_DIR
    from .upstream_config import UpstreamConfig, load_mel_tables, load_upstream_config
except ImportError:  # pragma: no cover - direct module load fallback
    from withoutml.paths import UPSTREAM_DIR  # type: ignore[no-redef]
    from withoutml.upstream_config import (  # type: ignore[no-redef]
        UpstreamConfig,
        load_mel_tables,
        load_upstream_config,
    )

__all__ = [
    "N_SAMPLES",
    "RMS_THRESHOLD",
    "CONF_THRESHOLD",
    "VOTE_WINDOWS",
    "VOTE_THRESH",
    "extract_mfcc_block",
    "quantize_mfcc",
    "dequantize_output",
    "VoteState",
    "DetectionTrace",
    "MlDetector",
    "MLDetector",
    "process_stream",
]

N_SAMPLES = 16640  # (64 - 1) * 256 + 512 at 16 kHz (~1.04 s)
RMS_THRESHOLD = 0.02
CONF_THRESHOLD = 0.75
VOTE_WINDOWS = 4
VOTE_THRESH = 3

DEFAULT_MODEL_PATH = UPSTREAM_DIR / "models" / "siren_classifier_quantized.tflite"


@lru_cache(maxsize=1)
def _default_config() -> UpstreamConfig:
    return load_upstream_config()


@lru_cache(maxsize=1)
def _default_mel_tables() -> dict[str, np.ndarray]:
    return load_mel_tables()


def _as_mono_float(pcm) -> np.ndarray:
    """Convert an int16/float mono block to float64 in [-1, 1]."""
    arr = np.asarray(pcm)
    if arr.size != N_SAMPLES:
        raise ValueError(
            f"pcm block must contain exactly {N_SAMPLES} samples, got {arr.size}"
        )
    arr = arr.ravel()
    if arr.dtype.kind in "iu":
        return arr.astype(np.float64) / 32768.0
    if arr.dtype.kind == "f":
        return arr.astype(np.float64, copy=False)
    if arr.dtype.kind == "b":
        return arr.astype(np.float64)
    # Object / other dtypes: only accept values that convert cleanly.
    return np.asarray(pcm, dtype=np.float64).ravel()


def extract_mfcc_block(pcm, cfg: UpstreamConfig | None = None,
                       mel_tables: dict | None = None) -> np.ndarray:
    """Extract the ``(64, 13)`` MFCC block for one 16640-sample block.

    ``pcm`` is int16 (divided by 32768) or float in ``[-1, 1]`` (used
    as-is), of length ``N_SAMPLES``. Pre-emphasis is applied once over
    the whole block (``y[0] = x[0]``, ``y[n] = x[n] - 0.97*x[n-1]``)
    before framing, matching upstream.

    Args:
        pcm: Mono block of exactly 16640 samples (int16 or float).
        cfg: Upstream config; defaults to the pinned ``model_config.h``.
        mel_tables: Dict from :func:`load_mel_tables`; defaults to the
            pinned ``mel_tables.h`` (cached).

    Returns:
        MFCC array of shape ``(64, 13)``, float64.
    """
    cfg = cfg if cfg is not None else _default_config()
    tables = mel_tables if mel_tables is not None else _default_mel_tables()
    g_ham = np.asarray(tables["g_ham"], dtype=np.float64)
    g_mel_fb = np.asarray(tables["g_mel_fb"], dtype=np.float64)
    g_dct = np.asarray(tables["g_dct"], dtype=np.float64)

    x = _as_mono_float(pcm)

    # Per-block pre-emphasis over the whole block (not per frame).
    y = np.empty_like(x)
    y[0] = x[0]
    if x.size > 1:
        y[1:] = x[1:] - cfg.pre_emph * x[:-1]

    n_fft, hop, n_win = cfg.n_fft, cfg.hop, cfg.n_win
    starts = hop * np.arange(n_win)
    frames = y[starts[:, None] + np.arange(n_fft)]  # (64, 512)
    windowed = frames * g_ham

    spectrum = np.fft.rfft(windowed, n=n_fft, axis=1)  # (64, 257)
    # Power spectrum; DC and Nyquist bins have zero imaginary part.
    power = spectrum.real ** 2 + spectrum.imag ** 2  # (64, 257)

    mel_energy = power @ g_mel_fb.T  # (64, 40)
    db = 10.0 * np.log10(np.maximum(mel_energy, 1e-10))
    db = np.maximum(db, db.max() - 80.0)  # block-wide top-dB floor

    mfcc = db @ g_dct.T  # (64, 13)
    return np.asarray(mfcc, dtype=np.float64).reshape(n_win, cfg.n_mfcc)


def quantize_mfcc(mfcc, cfg: UpstreamConfig | None = None) -> np.ndarray:
    """Standardize and int8-quantize an MFCC block, firmware-style.

    ``z = (mfcc - mu) / std`` per coefficient, then
    ``q = clip(round(z / in_scale) + in_zp, -128, 127)`` using
    round-half-even (``np.round``) to mirror firmware/TFLite.
    """
    cfg = cfg if cfg is not None else _default_config()
    arr = np.asarray(mfcc, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] != cfg.mu.shape[0]:
        raise ValueError(
            f"mfcc last axis must have {cfg.mu.shape[0]} coefficients, "
            f"got shape {arr.shape}"
        )
    z = (arr - cfg.mu) / cfg.std
    q = np.round(z / cfg.in_scale) + cfg.in_zp
    return np.clip(q, -128, 127).astype(np.int8)


def dequantize_output(q2, cfg: UpstreamConfig | None = None) -> np.ndarray:
    """Dequantize a 2-element int8 model output to floats in ``[0, 1]``."""
    cfg = cfg if cfg is not None else _default_config()
    arr = np.asarray(q2).ravel()
    if arr.size != 2:
        raise ValueError(f"model output must have 2 values, got {arr.size}")
    return (arr.astype(np.float64) - cfg.out_zp) * cfg.out_scale


class VoteState:
    """Firmware 4-block / 3-vote state machine (see module docstring).

    Attributes:
        vote_count: Blocks counted in the current (incomplete) window.
        vote_siren: Siren votes counted in the current window.
        last_decision: Outcome of the most recent completed window;
            ``False`` when no window has completed yet / last was negative.
        last_vote_siren: Siren votes in the most recently completed
            window (0 before the first completion).
        is_decision_point: Whether the most recent :meth:`update` call
            completed a window.
    """

    def __init__(self, rms_threshold: float = RMS_THRESHOLD,
                 conf_threshold: float = CONF_THRESHOLD,
                 vote_windows: int = VOTE_WINDOWS,
                 vote_thresh: int = VOTE_THRESH) -> None:
        self.rms_threshold = float(rms_threshold)
        self.conf_threshold = float(conf_threshold)
        self.vote_windows = int(vote_windows)
        self.vote_thresh = int(vote_thresh)
        self.vote_count = 0
        self.vote_siren = 0
        self.last_decision = False
        self.last_vote_siren = 0
        self.is_decision_point = False

    # Aliases (handy for callers/tests using other naming conventions).
    @property
    def count(self) -> int:
        return self.vote_count

    @property
    def siren_votes(self) -> int:
        return self.vote_siren

    @property
    def siren_count(self) -> int:
        return self.vote_siren

    def reset(self) -> None:
        """Clear the current window (counters and last outcome)."""
        self.vote_count = 0
        self.vote_siren = 0
        self.last_decision = False
        self.last_vote_siren = 0
        self.is_decision_point = False

    def update(self, pred, confidence, rms_max) -> bool:
        """Update the vote state for one block.

        The AC-RMS gate is applied first: if ``rms_max`` is below the
        RMS threshold both counters reset and this block does not count
        toward any window. Otherwise the block counts toward the window,
        voting siren iff ``pred == 1`` and ``confidence >= 0.75``. At the
        4-block boundary the decision ``vote_siren >= 3`` is taken and
        the counters reset.

        Returns:
            ``True`` only when this call completes a window that fires
            (``>= 3`` siren votes); ``False`` otherwise (including a
            completed window that does not fire -- inspect
            ``is_decision_point`` / ``last_decision`` to distinguish).
        """
        self.is_decision_point = False
        if float(rms_max) < self.rms_threshold:
            self.vote_count = 0
            self.vote_siren = 0
            self.last_decision = False
            return False

        self.vote_count += 1
        if int(pred) == 1 and float(confidence) >= self.conf_threshold:
            self.vote_siren += 1

        if self.vote_count >= self.vote_windows:
            decision = self.vote_siren >= self.vote_thresh
            self.last_decision = bool(decision)
            self.last_vote_siren = self.vote_siren
            self.is_decision_point = True
            self.vote_count = 0
            self.vote_siren = 0
            return bool(decision)
        return False


@dataclass
class DetectionTrace:
    """Per-block detector output over a stream.

    ``times_s[i]`` is the *end* time of block ``i`` (when its samples
    have all arrived and the decision for that block is available).
    ``decisions[i]`` is ``True`` only at a block where a vote window
    completes with at least 3 siren votes -- ``False`` at every other
    block, including non-boundary blocks inside a window that later
    fires. ``raw_decisions[i]`` is the per-block argmax prediction
    (``pred == 1``) before voting/RMS gating. ``f0_hz`` is unused by
    the ML detector and stays ``None``.
    """

    times_s: np.ndarray
    scores: np.ndarray
    decisions: np.ndarray
    raw_decisions: np.ndarray
    f0_hz: np.ndarray | None = None


def _ac_rms(block_float: np.ndarray) -> float:
    """AC (mean-removed) RMS of a float mono block."""
    centered = block_float - block_float.mean()
    return float(np.sqrt(np.mean(centered ** 2)))


class MlDetector:
    """Quantized TFLite siren classifier with the upstream MFCC front-end."""

    def __init__(self, model_path: str | Path | None = None,
                 config: UpstreamConfig | None = None) -> None:
        self.config = config if config is not None else load_upstream_config()
        self.cfg = self.config  # alias
        self.model_path = (
            Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        )
        # Lazy tensorflow import (after TF_CPP_MIN_LOG_LEVEL above).
        import warnings

        import tensorflow as tf

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._interpreter = tf.lite.Interpreter(
                model_path=str(self.model_path)
            )
            self._interpreter.allocate_tensors()
        self.interpreter = self._interpreter
        self._input = self._interpreter.get_input_details()[0]
        self._output = self._interpreter.get_output_details()[0]
        self.input_details = self._input
        self.output_details = self._output

    def _probs_for_block(self, pcm) -> tuple[int, np.ndarray, float]:
        mfcc = extract_mfcc_block(pcm, cfg=self.config)
        q = quantize_mfcc(mfcc, cfg=self.config)
        self._interpreter.set_tensor(
            self._input["index"], q.reshape([1, self.config.n_win,
                                              self.config.n_mfcc])
        )
        self._interpreter.invoke()
        raw = self._interpreter.get_tensor(self._output["index"])
        probs = dequantize_output(raw, cfg=self.config)
        pred = int(np.argmax(probs))
        confidence = float(probs[pred])
        return pred, probs, confidence

    def score_block(self, pcm) -> tuple[int, np.ndarray, float]:
        """Score one 16640-sample block.

        Returns ``(pred, probs, confidence)`` where ``probs`` are the
        dequantized model outputs (shape ``(2,)``, ``[noise, siren]``,
        not renormalized -- as in firmware), ``pred`` is their argmax,
        and ``confidence`` is ``probs[pred]``.
        """
        return self._probs_for_block(pcm)

    def raw_scores(self, pcm) -> np.ndarray:
        """Dequantized model outputs ``(2,)`` for one block (for curves)."""
        _pred, probs, _conf = self._probs_for_block(pcm)
        return probs

    def process_stream(self, pcm, sr: int = 16000) -> DetectionTrace:
        """Run the detector over a mono stream in non-overlapping blocks.

        Blocks are ``N_SAMPLES`` long from the stream start (like the
        firmware ping-pong buffers). A final partial block shorter than
        ``N_SAMPLES`` is dropped. The RMS gate + vote logic is applied
        per block via :class:`VoteState`; raw per-block scores/preds are
        recorded for every complete block regardless of the gate.

        Raises:
            ValueError: If ``sr`` is not the model's native sample rate.
        """
        if int(sr) != self.config.sr:
            raise ValueError(
                f"ML detector requires sr={self.config.sr}, got {sr!r}"
            )
        arr = np.asarray(pcm).ravel()
        n_blocks = arr.size // N_SAMPLES

        times_s = np.empty(n_blocks, dtype=np.float64)
        scores = np.empty(n_blocks, dtype=np.float64)
        decisions = np.zeros(n_blocks, dtype=bool)
        raw_decisions = np.zeros(n_blocks, dtype=bool)

        state = VoteState()
        for i in range(n_blocks):
            block = arr[i * N_SAMPLES:(i + 1) * N_SAMPLES]
            if block.dtype.kind in "iu":
                block_float = block.astype(np.float64) / 32768.0
            else:
                block_float = np.asarray(block, dtype=np.float64)
            rms_max = _ac_rms(block_float)

            pred, probs, confidence = self.score_block(block)
            decision = state.update(pred, confidence, rms_max)

            times_s[i] = (i + 1) * N_SAMPLES / float(sr)
            scores[i] = float(probs[1])
            decisions[i] = bool(decision)
            raw_decisions[i] = pred == 1

        return DetectionTrace(
            times_s=times_s,
            scores=scores,
            decisions=decisions,
            raw_decisions=raw_decisions,
            f0_hz=None,
        )


# Convenience alias matching the usual capitalisation.
MLDetector = MlDetector


def process_stream(detector: MlDetector, pcm, sr: int = 16000) -> DetectionTrace:
    """Module-level convenience wrapper around ``MlDetector.process_stream``."""
    return detector.process_stream(pcm, sr=sr)
