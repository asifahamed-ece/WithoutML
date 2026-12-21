"""Final held-out comparison: long streams, scored the way the firmware runs.

Rules, fixed before any result was seen:

* Every stream is 20 blocks of 16640 samples (20.8 s), so the ML vote gets
  five decisions. A siren starts at a random point of one vote cycle.
* Both detectors get identical int16 audio, at several loudness levels.
* Both are scored at firmware granularity: a decision exists only at the end
  of a 1.04 s block. The DSP detector also works in blocks on the device, so
  its 10 ms frame latency is not what a user would see.
* A siren counts as detected at the first decision after its onset. Firing
  before the onset is reported separately as a false alarm on the bed.
* Confidence intervals resample source recordings, not clips.
"""
from __future__ import annotations

import numpy as np

from .dsp_detector import DspConfig, FrameFeatures, frame_features_stream, run_state_machine
from .ml_detector import VoteState

SR = 16000
BLOCK = 16640
BLOCK_S = BLOCK / SR
N_BLOCKS = 20
STREAM_N = BLOCK * N_BLOCKS
VOTE_S = 4 * BLOCK_S
RMS_GATE = 0.02

_QUIET = FrameFeatures(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def block_times(n_blocks: int) -> np.ndarray:
    """Time at which each block's decision becomes available."""
    return (np.arange(n_blocks) + 1) * BLOCK_S


def dsp_block_decisions(pcm: np.ndarray, cfg: DspConfig) -> np.ndarray:
    """DSP decision per block, as ``inference_task_dsp`` computes it.

    The firmware frames each block on its own, resets the detector on quiet
    blocks, and reports a siren when any frame in the block was ON.
    """
    features: list[FrameFeatures] = []
    owner: list[int] = []
    n_blocks = len(pcm) // BLOCK
    for b in range(n_blocks):
        block = pcm[b * BLOCK : (b + 1) * BLOCK].astype(np.float64) / 32768.0
        if np.sqrt(np.mean((block - block.mean()) ** 2)) < RMS_GATE:
            frames = [_QUIET]  # raw_conf 0 is the state machine's full reset
        else:
            frames = frame_features_stream(block, cfg)[1]
        features += frames
        owner += [b] * len(frames)
    on = run_state_machine(features, cfg)
    return np.bincount(np.array(owner)[on], minlength=n_blocks) > 0


def loud_blocks(pcm: np.ndarray) -> np.ndarray:
    """Blocks that pass the firmware's RMS gate."""
    blocks = pcm[: len(pcm) // BLOCK * BLOCK].reshape(-1, BLOCK) / 32768.0
    return blocks.std(axis=1) >= RMS_GATE


def vote(on, loud) -> np.ndarray:
    """The ML path's 3-of-4 vote applied to any per-block decisions."""
    state = VoteState()
    return np.array(
        [state.update(int(a), 1.0, 1.0 if b else 0.0) for a, b in zip(on, loud, strict=True)],
        dtype=bool,
    )


def ml_raw_block_decisions(pcm: np.ndarray, detector) -> np.ndarray:
    """ML block votes (siren at >= 0.75 confidence) before the 3-of-4 vote."""
    out = []
    for b, loud in enumerate(loud_blocks(pcm)):
        out.append(loud and detector.score_block(pcm[b * BLOCK : (b + 1) * BLOCK])[1][1] >= 0.75)
    return np.array(out, dtype=bool)


def ml_block_decisions(pcm: np.ndarray, detector) -> np.ndarray:
    """ML decision per block from the shipped gate and 3-of-4 vote."""
    return np.asarray(detector.process_stream(pcm).decisions, dtype=bool)


def loop(audio: np.ndarray, n: int, fade: int = 160) -> np.ndarray:
    """Repeat ``audio`` to ``n`` samples with short equal-power crossfades."""
    ramp = np.sin(np.linspace(0.0, np.pi / 2.0, fade))
    out = np.zeros(n + audio.size)
    start = 0
    while start < n:
        piece = audio.copy()
        if start:
            piece[:fade] *= ramp
        piece[-fade:] *= ramp[::-1]
        out[start : start + piece.size] += piece
        start += piece.size - fade
    return out[:n]


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def siren_stream(
    siren: np.ndarray, bed: np.ndarray, snr_db: float, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """Bed for the whole stream, siren from a random onset to the end."""
    onset = int((2 * BLOCK_S + rng.uniform(0.0, VOTE_S)) * SR)
    out = loop(bed, STREAM_N)
    out /= max(rms(out), 1e-9)
    tail = loop(siren, STREAM_N - onset)
    out[onset:] += tail / max(rms(tail), 1e-9) * 10.0 ** (snr_db / 20.0)
    return out, onset / SR


def horn_stream(
    horns: list[np.ndarray], bed: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Honks every 1.5-4 s over the same recording's background, at natural level."""
    out = loop(bed, STREAM_N)
    pos = int(rng.uniform(0.5, 2.0) * SR)
    ramp = np.sin(np.linspace(0.0, np.pi / 2.0, 160)) ** 2
    while True:
        horn = horns[int(rng.integers(len(horns)))]
        if pos + horn.size > STREAM_N:
            return out
        mask = np.ones(horn.size)
        mask[:160], mask[-160:] = ramp, ramp[::-1]
        seg = out[pos : pos + horn.size]
        out[pos : pos + horn.size] = seg * (1.0 - mask) + horn * mask
        pos += horn.size + int(rng.uniform(1.5, 4.0) * SR)


def to_pcm(x: np.ndarray, level: float) -> np.ndarray:
    """Scale to ``level`` RMS and clip to int16, as a loud microphone would."""
    y = x * (level / max(rms(x), 1e-9))
    return np.clip(np.rint(y * 32768.0), -32768, 32767).astype(np.int16)


def score_stream(decisions: np.ndarray, onset_s: float | None) -> dict:
    """``delay_s`` after onset (None if missed) and false-alarm information."""
    times = block_times(len(decisions))
    fired = times[np.asarray(decisions, dtype=bool)]
    if onset_s is None:
        return {"false_alarm": fired.size > 0, "delay_s": None}
    after = fired[fired > onset_s]
    return {
        "false_alarm": bool((fired <= onset_s).any()),
        "delay_s": float(after[0] - onset_s) if after.size else None,
    }


def grouped_ci(
    values: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """95% bootstrap interval of the mean, resampling whole source groups."""
    values = np.asarray(values, dtype=float)
    ids, inverse = np.unique(groups, return_inverse=True)
    total = np.bincount(inverse, weights=values)
    count = np.bincount(inverse)
    pick = np.random.default_rng(seed).integers(0, ids.size, (n_boot, ids.size))
    means = total[pick].sum(1) / count[pick].sum(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
