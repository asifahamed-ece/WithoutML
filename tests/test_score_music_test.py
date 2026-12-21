"""Scoring of the music false-alarm test (no board needed)."""

from __future__ import annotations

from scripts.score_music_test import assign, parse_log


def test_events_count_only_when_their_whole_window_is_inside_the_song(tmp_path) -> None:
    log = tmp_path / "x.log"
    log.write_text(
        "103.0 W (1) rescuepulse: SIREN DETECTED (DSP) [LEFT] [3/4]\n"   # window starts too early
        "106.0 I (2) rescuepulse: Background Noise (DSP) [0/4]\n"
        "110.0 W (3) rescuepulse: SIREN DETECTED [CENTER] (Conf: 1.00) [4/4]\n"
        "131.0 I (4) rescuepulse: Background Noise [0/4]\n"             # after the song
        "110.5 RP_PERF block env=ml idx=1 kind=ml_block us=1 rms=0 score=0.80 decision=1\n"
        "111.5 RP_PERF block env=ml idx=2 kind=ml_block us=1 rms=0 score=0.70 decision=1\n"
        "112.5 RP_PERF block env=dsp idx=3 kind=dsp_block us=1 rms=0 score=0.1 decision=1\n"
    )
    votes, blocks = parse_log(log)
    assert [b for _, b in blocks] == [True, False, True]  # ML needs the 0.75 gate
    schedule = [{"genre": "g", "title": "t", "speed": "1x", "start": 100.0, "end": 130.0}]
    assert dict(assign(votes, schedule, 4.16)) == {("g", "t", "1x"): [1, 2]}
