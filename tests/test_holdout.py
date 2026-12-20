"""Scoring rules of the final held-out comparison."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from tests.test_firmware_dsp_parity import c_detector  # noqa: F401  (fixture)
from withoutml.corpus import make_synthetic_siren
from withoutml.dsp_detector import DspConfig
from withoutml.holdout import (
    BLOCK,
    BLOCK_S,
    SR,
    STREAM_N,
    VOTE_S,
    dsp_block_decisions,
    grouped_ci,
    horn_stream,
    score_stream,
    siren_stream,
    to_pcm,
)
from withoutml.paths import REPO_ROOT


def test_dsp_blocks_match_the_compiled_firmware(c_detector) -> None:  # noqa: F811
    """Includes a quiet block, where the firmware resets the detector."""
    rng = np.random.default_rng(1)
    wail = 0.2 * np.asarray(make_synthetic_siren("wail", 2.2, SR, rng), dtype=float)
    x = np.concatenate([wail[: 2 * BLOCK], np.zeros(BLOCK), wail[: 2 * BLOCK]])
    pcm = np.rint(x * 32768).astype(np.int16)
    cfg = DspConfig.from_json(REPO_ROOT / "configs" / "dsp_params.json")

    c_detector.siren_dsp_init(None)
    expected = []
    for b in range(5):
        block = np.ascontiguousarray(pcm[b * BLOCK : (b + 1) * BLOCK])
        if b == 2:
            c_detector.siren_dsp_reset()
            expected.append(False)
            continue
        ptr = block.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
        expected.append(c_detector.siren_dsp_process(ptr, BLOCK, None, None, None))
    assert any(expected)
    assert dsp_block_decisions(pcm, cfg).tolist() == expected


def test_delay_is_measured_from_onset_to_block_end() -> None:
    decisions = np.zeros(20, bool)
    decisions[4] = True
    result = score_stream(decisions, onset_s=3.0)
    assert result["delay_s"] == pytest.approx(5 * BLOCK_S - 3.0)
    assert result["false_alarm"] is False


def test_firing_only_before_onset_is_a_false_alarm_and_a_miss() -> None:
    decisions = np.zeros(20, bool)
    decisions[0] = True
    assert score_stream(decisions, onset_s=3.0) == {"false_alarm": True, "delay_s": None}


def test_siren_stream_has_requested_snr_and_onset_within_one_vote_cycle() -> None:
    rng = np.random.default_rng(0)
    siren = np.sin(np.arange(3 * SR) * 0.3)
    bed = np.random.default_rng(1).standard_normal(3 * SR)
    stream, onset = siren_stream(siren, bed, 10.0, rng)
    assert stream.size == STREAM_N
    assert 2 * BLOCK_S <= onset <= 2 * BLOCK_S + VOTE_S
    k = int(onset * SR)
    gain = np.mean(stream[k:] ** 2) / np.mean(stream[:k] ** 2)
    assert 10 * np.log10(gain - 1) == pytest.approx(10.0, abs=0.5)


def test_horn_stream_contains_several_honks() -> None:
    horn = np.full(SR, 0.5)
    out = horn_stream([horn], np.full(SR, 0.01), np.random.default_rng(0))
    loud = out > 0.4
    assert out.size == STREAM_N
    assert 3 <= np.count_nonzero(np.diff(loud.astype(int)) == 1) <= 9


def test_level_sets_rms_and_clips_to_int16() -> None:
    noise = np.random.default_rng(0).standard_normal(SR)
    assert np.std(to_pcm(noise, 0.1) / 32768.0) == pytest.approx(0.1, rel=0.01)
    assert to_pcm(noise, 2.0).max() == 32767


def test_confidence_interval_treats_one_recording_as_one_sample() -> None:
    """100 clips of 2 recordings carry far less information than 100 recordings."""
    values = np.repeat([0.0, 1.0], 50)
    low, high = grouped_ci(values, np.repeat([0, 1], 50))
    assert (low, high) == (0.0, 1.0)


def test_vote_needs_three_of_four_and_restarts_on_quiet() -> None:
    from withoutml.holdout import vote

    on, loud = [1, 1, 0, 1, 1, 1, 0, 0], [1] * 8
    assert vote(on, loud).tolist() == [False] * 3 + [True] + [False] * 4
    # A quiet block throws away the votes collected so far.
    assert not vote([1, 1, 0, 1, 1], [1, 1, 0, 1, 1]).any()


def test_firmware_dsp_vote_matches_host(tmp_path) -> None:
    import shutil
    import subprocess

    from withoutml.holdout import vote
    from withoutml.paths import REPO_ROOT

    if shutil.which("gcc") is None:
        pytest.skip("gcc not available")
    rng = np.random.default_rng(0)
    on, loud = rng.random(400) < 0.7, rng.random(400) < 0.9
    main_c = tmp_path / "t.c"
    main_c.write_text(
        '#include <stdio.h>\n#include "siren_vote.h"\n'
        "int main(void){siren_vote_t v={0};int on,loud,siren;"
        'while(scanf("%d %d",&on,&loud)==2){siren=0;'
        "if(!loud)siren_vote_reset(&v);"
        "else if(siren_vote_add(&v,on))siren=v.siren;"
        'printf("%d\\n",siren);}return 0;}\n'
    )
    exe = tmp_path / "t"
    src = REPO_ROOT / "firmware" / "src"
    subprocess.run(["gcc", "-Wall", "-Werror", f"-I{src}", str(main_c), "-o", str(exe)], check=True)
    feed = "".join(f"{int(a)} {int(b)}\n" for a, b in zip(on, loud, strict=True))
    out = subprocess.run([str(exe)], input=feed, capture_output=True, text=True, check=True)
    assert [x == "1" for x in out.stdout.split()] == vote(on, loud).tolist()
