"""The tuner must not reward a detector for firing on everything."""

from __future__ import annotations

import numpy as np

from scripts.tune_dsp import _is_better, _score_candidate
from withoutml.dsp_detector import DspConfig, FrameFeatures

# Fires on the third loud frame; no smoothing, no F0 gate.
CFG = DspConfig(ema_alpha=1.0, conf_on=0.5, sustain_on_frames=3, gate_steady_tones=False)
N = 100


def _item(
    label: int, mode: str, loud_from: int | None, onset_s: float = 0.0, group: str = "a"
) -> dict:
    """Features that rescore to full confidence from ``loud_from`` onwards."""
    feats = []
    for i in range(N):
        loud = loud_from is not None and i >= loud_from
        feats.append(
            FrameFeatures(
                rms=0.5, band_ratio=1.0 if loud else 0.0, noise_floor=1.0,
                snr=100.0 if loud else 0.0, harmonic_score=100.0 if loud else 0.0,
                f0_hz=500.0, raw_conf=1.0 if loud else 0.01, peak_hz=500.0,
            )
        )
    return {
        "item_id": "x", "group": group, "label": label, "mode": mode, "onset_s": onset_s,
        "times_s": np.arange(N) * 0.01, "features": feats,
    }


def test_score_reports_false_alarm_rate_and_balanced_accuracy() -> None:
    items = [
        _item(1, "clip", 0),
        _item(1, "clip", 0),
        _item(0, "clip", 0),
        _item(0, "noise_stream", None),
    ]
    score = _score_candidate(items, CFG)
    assert (score["tp"], score["fp"], score["fn"], score["tn"]) == (2, 1, 0, 1)
    assert score["false_alarm_rate"] == 0.5
    assert score["balanced_accuracy"] == 0.75


def test_firing_before_the_siren_starts_is_not_a_detection() -> None:
    early = _item(1, "stream", loud_from=0, onset_s=0.5)
    on_time = _item(1, "stream", loud_from=50, onset_s=0.5)
    score = _score_candidate([early, on_time], CFG)
    assert (score["tp"], score["fn"], score["n_early"]) == (1, 1, 1)
    assert score["mean_latency_s"] > 0.0


def _score(recall: float, far: float, idx: int = 0, latency: float = 1.0) -> dict:
    return {"recall": recall, "false_alarm_rate": far, "mean_latency_s": latency,
            "grid_idx": idx}


def test_always_firing_loses_to_a_candidate_within_the_false_alarm_cap() -> None:
    always = _score(recall=1.0, far=1.0)
    sane = _score(recall=0.8, far=0.04)
    assert _is_better(sane, always, max_far=0.05)
    assert not _is_better(always, sane, max_far=0.05)


def test_recall_decides_between_candidates_within_the_cap() -> None:
    assert _is_better(_score(0.9, 0.05), _score(0.8, 0.0), max_far=0.05)


def test_lowest_false_alarm_rate_wins_when_nothing_meets_the_cap() -> None:
    assert _is_better(_score(0.5, 0.2), _score(0.9, 0.6), max_far=0.05)


def test_latency_breaks_recall_ties() -> None:
    assert _is_better(_score(0.8, 0.0, 1, 0.2), _score(0.8, 0.0, 0, 0.9), max_far=0.05)


def test_false_alarm_rate_is_the_worst_capped_noise_group() -> None:
    """Many road-noise clips must not hide a detector that fires on horns."""
    items = [_item(0, "clip", None, group="public") for _ in range(9)]
    items += [_item(0, "clip", 0, group="car_horn")]
    score = _score_candidate(items, CFG)
    assert score["false_alarm_rate"] == 1.0
    assert score["group_rates"] == {"public": 0.0, "car_horn": 1.0}


def test_uncapped_sounds_are_reported_but_do_not_drive_the_cap() -> None:
    items = [_item(0, "clip", None, group="public"), _item(0, "clip", 0, group="church_bells")]
    score = _score_candidate(items, CFG)
    assert score["false_alarm_rate"] == 0.0
    assert score["group_rates"]["church_bells"] == 1.0


def test_recall_averages_siren_groups_equally() -> None:
    items = [_item(1, "clip", 0, group="public") for _ in range(3)]
    items += [_item(1, "clip", None, group="esc50")]
    assert _score_candidate(items, CFG)["recall"] == 0.5
