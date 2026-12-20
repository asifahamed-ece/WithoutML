"""Host DSP siren detector: per-frame features and raw confidence (Task 5).

Scope is frame features + raw score only. Temporal logic (EMA,
hysteresis, sustain counters, pitch-glide gate) is Task 6;
:meth:`DspDetector._decide` is the single replacement point for it.

Design choices:
- Periodic Hann window, ``w[n] = 0.5 - 0.5*cos(2*pi*n/N)`` for
- ``n = 0..N-1`` (not ``np.hanning``, whose symmetric variant uses an
  ``N-1`` denominator and zeroes the last sample).
- No pre-emphasis: ``DspConfig.pre_emph`` is retained in the config
  (default 0.0, off) but deliberately not applied -- this extractor
  works on raw PCM, unlike the ML front-end.
- ``peak_hz`` is the frequency of the largest PSD bin among bins >= 1.
- ``snr`` is the strongest siren-band bin over the *median* siren-band bin,
  in dB. The floor must come from inside the band: recordings with little
  content above a few kHz have near-empty top bins, and a full-spectrum
  percentile then makes every frame look like a huge SNR.
- Stream times are frame-end times, ``(start + frame_size) / sr``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
import json

import numpy as np


__all__ = [
    "DspConfig",
    "FrameFeatures",
    "DetectionTrace",
    "extract_frame_features",
    "frame_features_stream",
    "rescore_features",
    "DspDetector",
    "GlideGate",
    "run_state_machine",
]


# ---------------------------------------------------------------------------
# DspConfig
# ---------------------------------------------------------------------------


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
    harm_ref: float = 16.0
    snr_min_db: float = 20.0
    snr_ref_db: float = 40.0
    pre_emph: float = 0.0

    # Task 6 temporal logic defaults
    ema_alpha: float = 0.35
    conf_on: float = 0.55
    conf_off: float = 0.35
    sustain_on_frames: int = 3
    sustain_off_frames: int = 8
    # Pitch tracker and glide gate (see GlideGate)
    track_keep_ratio: float = 0.4      # keep the track if it scores this much of the best
    track_max_step_bins: int = 1       # pitch change per frame, in 31.25 Hz bins
    track_max_gap_frames: int = 3      # frames a track survives without support
    min_glide_hz: float = 125.0        # smooth movement that marks a siren
    glide_hold_frames: int = 50        # gate stays open this long after a glide
    glide_min_raw_conf: float = 0.3    # weaker frames cannot extend a track
    gate_steady_tones: bool = True

    def to_json(self) -> dict:
        """Return a dict of every dataclass field (useful for JSON round-trips)."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict) -> DspConfig:
        """Build a ``DspConfig`` from a dict.

        Keys starting with ``_`` are silently ignored.  Any key that is not a
        known dataclass field (and does not start with ``_``) raises ``ValueError``
        listing the unexpected keys.
        """
        known = {f.name for f in fields(cls)}
        unexpected: list[str] = []
        clean: dict = {}
        for k, v in data.items():
            if k.startswith("_"):
                # silently ignore underscore-prefixed keys (e.g. ``_meta``)
                continue
            if k not in known:
                unexpected.append(k)
            else:
                clean[k] = v
        if unexpected:
            raise ValueError(f"Unknown DspConfig keys: {unexpected}")
        return cls(**clean)

    @classmethod
    def from_json(cls, path: str | Path) -> DspConfig:
        """Load a ``DspConfig`` from a JSON file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# FrameFeatures dataclass
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class FrameFeatures:
    rms: float
    band_ratio: float
    noise_floor: float
    snr: float
    harmonic_score: float
    f0_hz: float
    raw_conf: float
    peak_hz: float
    #: Comb score of every F0 candidate bin, for the pitch tracker.
    comb_scores: np.ndarray | None = None


@dataclass(eq=False)
class DetectionTrace:
    times_s: np.ndarray
    scores: np.ndarray
    decisions: np.ndarray
    f0_hz: np.ndarray


class DspDetector:
    """DSP siren detector: frame features + temporal state machine."""

    def __init__(self, cfg: DspConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else DspConfig()

    @classmethod
    def from_params(cls, path: str | Path | None = None) -> "DspDetector":
        """Load ``DspConfig`` from ``configs/dsp_params.json`` (or ``path``)."""
        if path is None:
            from .paths import REPO_ROOT

            path = REPO_ROOT / "configs" / "dsp_params.json"
        return cls(DspConfig.from_json(path))

    def _decide(self, features_list: list[FrameFeatures]) -> np.ndarray:
        return run_state_machine(features_list, self.cfg)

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


# ---------------------------------------------------------------------------
# Feature extraction helpers (periodic Hann window, etc.)
# ---------------------------------------------------------------------------

def _periodic_hann(n: int) -> np.ndarray:
    idx = np.arange(n, dtype=float)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * idx / float(n))


def _peak_psd(psd: np.ndarray) -> np.ndarray:
    """peak(bin) = max(psd[bin-1:bin+2]) with the index clipped at edges."""
    padded = np.pad(psd, 1, mode="edge")
    return np.maximum(np.maximum(padded[:-2], padded[1:-1]), padded[2:])


def _raw_confidence(
    rms: float, band_ratio: float, snr_db: float, harmonic_score: float, cfg: DspConfig
) -> float:
    """Combine one frame's features into a 0..1 siren confidence."""
    if rms < cfg.rms_min:
        return 0.0

    def ramp(value: float, low: float, high: float) -> float:
        if high <= low:
            return 0.0
        return min(max((value - low) / (high - low), 0.0), 1.0)

    return (
        0.5 * ramp(harmonic_score, 0.0, cfg.harm_ref)
        + 0.3 * ramp(snr_db, cfg.snr_min_db, cfg.snr_ref_db)
        + 0.2 * ramp(band_ratio, 0.35, 0.55)
    )


def rescore_features(
    features: list[FrameFeatures], cfg: DspConfig
) -> list[FrameFeatures]:
    """Recompute ``raw_conf`` for already extracted features.

    Lets the tuner vary the scoring references without repeating the FFTs.
    """
    return [
        replace(
            f,
            raw_conf=_raw_confidence(
                f.rms, f.band_ratio, f.snr, f.harmonic_score, cfg
            ),
        )
        for f in features
    ]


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
    band_mask = (freqs >= cfg.band_low_hz) & (freqs <= cfg.band_high_hz)
    band_mask[0] = False  # total power is over bins >= 1
    if total_power > 0.0:
        band_ratio = float(np.sum(psd[band_mask]) / total_power)
    else:
        band_ratio = 0.0

    band_psd = psd[band_mask]
    noise_floor = float(np.median(band_psd)) if band_psd.size else 0.0
    mean_psd = float(np.mean(non_dc)) if non_dc.size else 0.0
    peak_arr = _peak_psd(psd) if psd.size else np.empty(0, dtype=float)

    candidates = np.flatnonzero(
        (freqs >= cfg.f0_min_hz) & (freqs <= cfg.f0_max_hz)
    )
    if candidates.size == 0:
        raise ValueError("no candidate f0 bins in [f0_min_hz, f0_max_hz]")

    harmonics = int(cfg.harmonics)
    denom = harmonics * mean_psd
    if denom > 0.0 and np.isfinite(denom):
        score_arr = np.zeros(candidates.size, dtype=float)
        half_steps = np.arange(1, harmonics + 1, dtype=float)
        for h in half_steps:
            hi_idx = np.clip(
                np.rint(h * candidates).astype(np.int64), 0, psd.size - 1
            )
            lo_idx = np.clip(
                np.rint((h + 0.5) * candidates).astype(np.int64), 0, psd.size - 1
            )
            score_arr += peak_arr[hi_idx] - peak_arr[lo_idx]
        score_arr /= denom
        best_pos = int(np.argmax(score_arr))
        best_bin = int(candidates[best_pos])
        best_score = float(score_arr[best_pos])
    else:
        score_arr = np.zeros(candidates.size, dtype=float)
        best_bin = int(candidates[0])
        best_score = 0.0

    harmonic_score = float(best_score) if np.isfinite(best_score) else 0.0
    f0_hz = float(best_bin * bin_hz)
    peak_hz = (
        float(freqs[int(np.argmax(non_dc)) + 1]) if non_dc.size and psd.size > 1 else 0.0
    )
    snr = (
        float(10.0 * np.log10(np.max(band_psd) / noise_floor))
        if noise_floor > 0.0
        else 0.0
    )
    if not np.isfinite(snr):
        snr = 0.0

    raw_conf = _raw_confidence(rms, band_ratio, snr, harmonic_score, cfg)

    return FrameFeatures(
        rms=float(rms),
        band_ratio=float(band_ratio),
        noise_floor=float(noise_floor),
        snr=float(snr),
        harmonic_score=float(harmonic_score),
        f0_hz=float(f0_hz),
        raw_conf=float(raw_conf),
        peak_hz=float(peak_hz),
        comb_scores=score_arr,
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


# ---------------------------------------------------------------------------
# Module-level pure function for exact testing
# ---------------------------------------------------------------------------


class GlideGate:
    """Opens when the tracked pitch glides smoothly, as a siren's does.

    Horns, alarms and bells hold their pitch, but the frame-by-frame F0
    estimate hops between multiples of it, so the plain range of recent F0
    values looks like modulation. This gate follows one pitch instead: the
    track moves at most ``track_max_step_bins`` per frame, keeps going while
    its comb score is at least ``track_keep_ratio`` of the best candidate,
    and restarts on the best candidate after ``track_max_gap_frames``
    unsupported frames. Once one unbroken track covers ``min_glide_hz`` the
    gate is open for ``glide_hold_frames`` frames.

    Two-tone (hi-lo) sirens jump between fixed pitches and do not open it.
    """

    def __init__(self, cfg: DspConfig) -> None:
        self.cfg = cfg
        self.bin_hz = float(cfg.sample_rate) / float(cfg.frame_size)
        self.first_bin = int(np.ceil(cfg.f0_min_hz / self.bin_hz))
        self.reset()

    def reset(self) -> None:
        self.track: int | None = None
        self.gap = 0
        self.low = self.high = 0
        self.hold = 0

    def _start(self, position: int) -> None:
        self.track = self.low = self.high = position
        self.gap = 0

    def _supported_position(self, feat: FrameFeatures, best: int) -> int | None:
        """Where the track continues in this frame, or None."""
        step = int(self.cfg.track_max_step_bins)
        if feat.comb_scores is None:  # only the best pitch is known
            return best if abs(best - self.track) <= step else None
        low = max(0, self.track - step)
        near = feat.comb_scores[low : self.track + step + 1]
        offset = int(np.argmax(near))
        if near[offset] < self.cfg.track_keep_ratio * feat.harmonic_score:
            return None
        return low + offset

    def update(self, feat: FrameFeatures) -> bool:
        cfg = self.cfg
        strong = feat.raw_conf >= cfg.glide_min_raw_conf
        best = int(round(feat.f0_hz / self.bin_hz)) - self.first_bin
        position = None
        if strong and self.track is not None:
            position = self._supported_position(feat, best)

        if position is not None:
            self.track = position
            self.gap = 0
            self.low = min(self.low, position)
            self.high = max(self.high, position)
            if (self.high - self.low) * self.bin_hz >= cfg.min_glide_hz:
                self.hold = int(cfg.glide_hold_frames)
                self._start(position)
        else:
            self.gap += 1
            if self.track is None or self.gap > cfg.track_max_gap_frames:
                self.track = None
                if strong:
                    self._start(best)

        is_open = self.hold > 0
        if is_open:
            self.hold -= 1
        return is_open


def run_state_machine(features_list: list[FrameFeatures], cfg: DspConfig) -> np.ndarray:
    """Run the temporal state machine over a list of ``FrameFeatures``.

    Returns a bool ``np.ndarray`` of the same length as ``features_list``:
    ``True`` = siren detected for that frame.

    Rules (evaluated in order for each frame):

    1. **Quiet reset:** a frame with ``raw_conf <= 0.0`` (RMS below the
       gate) resets both sustain counters, forces IDLE, drops the EMA to
       zero and emits ``False``.
    2. **EMA:** ``ema = alpha*raw_conf + (1-alpha)*ema``; before the first
       non-quiet frame, ``ema`` is the frame's own ``raw_conf``.
    3. **Glide gate:** open for a while after the tracked pitch has moved
       smoothly by ``min_glide_hz`` (see :class:`GlideGate`). With the gate
       closed, IDLE gets no credit and ON counts the frame as an off frame.
       ``min_glide_hz = 0.0`` or ``gate_steady_tones = False`` disables it.
    4. **Hysteresis + sustain:**
       - IDLE: an open gate and ``ema >= conf_on`` increments
         ``on_count``; at ``sustain_on_frames`` the state becomes ON and
         the decision is ``True``. Any other frame resets ``on_count``.
       - ON: ``ema < conf_off`` or a closed gate increments ``off_count``;
         at ``sustain_off_frames`` the state becomes IDLE and the
         decision is ``False``. Otherwise the decision stays ``True``.

    Boundary rules: ``ema == conf_on`` counts as on; ``ema < conf_off``
    counts as off (and any non-quiet frame with ``ema >= conf_off`` clears
    the off counter).
    """
    n = len(features_list)
    if n == 0:
        return np.empty(0, dtype=bool)

    decisions = np.zeros(n, dtype=bool)
    ema: float | None = None
    gate = GlideGate(cfg)
    gate_enabled = bool(cfg.gate_steady_tones) and cfg.min_glide_hz > 0.0
    state_on = False
    on_count = 0
    off_count = 0

    for i, feat in enumerate(features_list):
        raw_conf = float(feat.raw_conf)

        # --- Rule 1: Quiet reset ---
        if raw_conf <= 0.0:
            state_on = False
            on_count = 0
            off_count = 0
            ema = 0.0
            gate.reset()
            decisions[i] = False
            continue

        # --- Rule 2: EMA ---
        if ema is None:
            ema = raw_conf
        else:
            ema = cfg.ema_alpha * raw_conf + (1.0 - cfg.ema_alpha) * ema

        # --- Rule 3: glide gate ---
        gate_open = gate.update(feat) if gate_enabled else True

        # --- Rule 4: Hysteresis + sustain ---
        if not state_on:
            # IDLE state
            if gate_open and ema >= cfg.conf_on:
                on_count += 1
                if on_count >= cfg.sustain_on_frames:
                    state_on = True
                    off_count = 0
                    decisions[i] = True
            else:
                on_count = 0
        else:
            # ON state
            if not gate_open or ema < cfg.conf_off:
                off_count += 1
                if off_count >= cfg.sustain_off_frames:
                    state_on = False
                    on_count = 0
                    decisions[i] = False
                else:
                    # still ON until the off sustain completes
                    decisions[i] = True
            else:
                off_count = 0
                decisions[i] = True

    return decisions