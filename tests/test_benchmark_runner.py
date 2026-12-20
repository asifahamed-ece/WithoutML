"""Offline tests for the benchmark runner (Task 7).

Uses a scripted fake detector plus a tiny synthetic manifest on ``tmp_path``
so no TensorFlow, tuned params or network are needed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from withoutml.benchmark import (
    CSV_COLUMNS,
    load_manifest,
    resolve_audio_path,
    run_benchmark,
    summarise,
)
from withoutml.corpus import make_synthetic_noise, make_synthetic_siren

SR = 16000
FRAME_END_S = 0.032  # end time of a 512-sample frame at 16 kHz


class FakeTrace:
    def __init__(self, times_s, scores, decisions, raw_decisions=None):
        self.times_s = np.asarray(times_s, dtype=float)
        self.scores = np.asarray(scores, dtype=float)
        self.decisions = np.asarray(decisions, dtype=bool)
        self.f0_hz = np.zeros_like(self.times_s)
        if raw_decisions is not None:
            self.raw_decisions = np.asarray(raw_decisions, dtype=bool)


class FakeDetector:
    """Returns a fixed trace; optionally empty for very short input."""

    def __init__(self, trace: FakeTrace | None = None, per_second: bool = False):
        self.trace = trace or FakeTrace([1.5, 2.5, 3.5], [0.9, 0.3, 0.8], [True, False, True])
        self.per_second = per_second

    def process_stream(self, pcm, sr: int = 16000) -> FakeTrace:
        if pcm.size < 512:
            return FakeTrace([], [], [])
        return self.trace


def _write_wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    sf.write(str(path), np.asarray(x, dtype=np.float32), sr, subtype="PCM_16")


def _manifest(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "manifests" / "benchmark_v1.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def build_corpus(tmp_path: Path) -> tuple[list[dict], Path]:
    """Tiny manifest laid out like build_synthetic_corpus (paths relative to out dir)."""
    out = tmp_path / "processed"
    (out / "siren").mkdir(parents=True)
    (out / "noise").mkdir(parents=True)

    rng = np.random.default_rng(42)
    rows = []

    # label 1: siren clip
    siren = make_synthetic_siren("wail", 3.0, SR, rng)
    _write_wav(out / "siren" / "s_clip.wav", siren)
    rows.append({
        "item_id": "s_clip", "path": "siren/s_clip.wav", "label": 1, "split": "test",
        "mode": "clip", "snr_db": None, "siren_type": "wail", "noise_type": None,
        "onset_s": 0.0, "duration_s": 3.0, "source_id": "src_s1",
    })

    # label 0: noise clip
    noise = make_synthetic_noise("white", 3.0, SR, rng)
    _write_wav(out / "noise" / "n_clip.wav", noise)
    rows.append({
        "item_id": "n_clip", "path": "noise/n_clip.wav", "label": 0, "split": "test",
        "mode": "clip", "snr_db": 5.0, "siren_type": None, "noise_type": "white",
        "onset_s": 0.0, "duration_s": 3.0, "source_id": "src_n1",
    })

    # label 1: stream (12 s)
    stream_noise = make_synthetic_noise("white", 12.0, SR, rng) * 0.2
    _write_wav(out / "siren" / "s_stream.wav", stream_noise + 0.1)
    rows.append({
        "item_id": "s_stream", "path": "siren/s_stream.wav", "label": 1, "split": "test",
        "mode": "stream", "snr_db": 0.0, "siren_type": "wail", "noise_type": "white",
        "onset_s": 2.0, "duration_s": 12.0, "source_id": "src_s1",
    })

    # label 0: noise_stream (12 s)
    noise_stream = make_synthetic_noise("pink", 12.0, SR, rng) * 0.2
    _write_wav(out / "noise" / "n_stream.wav", noise_stream)
    rows.append({
        "item_id": "n_stream", "path": "noise/n_stream.wav", "label": 0, "split": "test",
        "mode": "noise_stream", "snr_db": None, "siren_type": None, "noise_type": "pink",
        "onset_s": 0.0, "duration_s": 12.0, "source_id": "src_n1",
    })

    # a dev row that must not be evaluated on split=test
    rows.append({
        "item_id": "dev_only", "path": "siren/s_clip.wav", "label": 1, "split": "dev",
        "mode": "clip", "snr_db": None, "siren_type": "wail", "noise_type": None,
        "onset_s": 0.0, "duration_s": 3.0, "source_id": "src_s2",
    })

    # manifest sits in tmp_path/manifests, corpus at tmp_path/processed
    return rows, _manifest(tmp_path, rows)


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class TestRunBenchmark:
    def test_csv_header_and_rows(self, tmp_path):
        rows, manifest = build_corpus(tmp_path)
        out = tmp_path / "out"
        csv_path = run_benchmark(FakeDetector(), manifest, "test", out, "fake")

        assert csv_path == out / "fake_test_default.csv"
        reader = csv.reader(open(csv_path, newline="", encoding="utf-8"))
        assert next(reader) == CSV_COLUMNS
        got = _read_csv(csv_path)
        assert [r["item_id"] for r in got] == [
            "n_clip", "s_clip", "n_stream", "s_stream"
        ]  # sorted by (mode, item_id); dev_only excluded
        assert all(r["split"] == "test" and r["detector"] == "fake" for r in got)

    def test_latency_is_first_decision_minus_onset(self, tmp_path):
        rows, manifest = build_corpus(tmp_path)
        trace = FakeTrace([1.5, 2.5, 3.5], [0.9, 0.3, 0.8], [False, True, True])
        csv_path = run_benchmark(FakeDetector(trace), manifest, "test", tmp_path / "out", "fake")
        by_id = {r["item_id"]: r for r in _read_csv(csv_path)}

        # stream: first True at 2.5, onset 2.0 -> 0.5
        assert float(by_id["s_stream"]["latency_s"]) == pytest.approx(0.5)
        assert by_id["s_stream"]["pred"] == "1"
        # clip rows carry no latency
        assert by_id["s_clip"]["latency_s"] == ""
        assert by_id["n_clip"]["latency_s"] == ""

    def test_detector_firing_before_onset_reports_negative_latency(self, tmp_path):
        rows, manifest = build_corpus(tmp_path)
        trace = FakeTrace([1.0], [0.8], [True])
        csv_path = run_benchmark(FakeDetector(trace), manifest, "test", tmp_path / "out", "fake")
        stream = {r["item_id"]: r for r in _read_csv(csv_path)}["s_stream"]
        assert float(stream["latency_s"]) == pytest.approx(-1.0)

    def test_noise_stream_is_false_alarm(self, tmp_path):
        rows, manifest = build_corpus(tmp_path)
        trace = FakeTrace([1.0], [0.8], [True])
        csv_path = run_benchmark(FakeDetector(trace), manifest, "test", tmp_path / "out", "fake")
        noise = {r["item_id"]: r for r in _read_csv(csv_path)}["n_stream"]
        assert noise["label"] == "0"
        assert noise["pred"] == "1"
        assert noise["detected"] == "True"

    def test_short_audio_yields_no_detection(self, tmp_path):
        short = tmp_path / "short.wav"
        _write_wav(short, np.zeros(100, dtype=np.float32))
        manifest = _manifest(tmp_path, [{
            "item_id": "tiny", "path": "short.wav", "label": 1, "split": "test",
            "mode": "clip", "snr_db": None, "siren_type": None, "noise_type": None,
            "onset_s": 0.0, "duration_s": 0.006, "source_id": "tiny_src",
        }])
        fake = FakeDetector()
        fake.per_second = True  # ensure FakeDetector's short-input path is exercised
        csv_path = run_benchmark(fake, manifest, "test", tmp_path / "out", "fake")
        row = _read_csv(csv_path)[0]
        assert row["pred"] == "0"
        assert row["detected"] == "False"
        assert float(row["score"]) == 0.0
        assert row["latency_s"] == ""

    def test_missing_manifest_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="manifest not found"):
            run_benchmark(FakeDetector(), tmp_path / "nope.jsonl", "test", tmp_path, "fake")

    def test_unknown_split_raises(self, tmp_path):
        rows, manifest = build_corpus(tmp_path)
        with pytest.raises(ValueError, match="split must be"):
            run_benchmark(FakeDetector(), manifest, "train", tmp_path / "out", "fake")

    def test_split_with_no_rows_raises(self, tmp_path):
        manifest = _manifest(tmp_path, [{
            "item_id": "only_dev", "path": "x.wav", "label": 1, "split": "dev",
            "mode": "clip", "snr_db": None, "siren_type": None, "noise_type": None,
            "onset_s": 0.0, "duration_s": 3.0, "source_id": "s",
        }])
        with pytest.raises(ValueError, match="no rows with split='test'"):
            run_benchmark(FakeDetector(), manifest, "test", tmp_path / "out", "fake")

    def test_missing_audio_names_item_and_path(self, tmp_path):
        manifest = _manifest(tmp_path, [{
            "item_id": "gone", "path": "missing.wav", "label": 1, "split": "test",
            "mode": "clip", "snr_db": None, "siren_type": None, "noise_type": None,
            "onset_s": 0.0, "duration_s": 3.0, "source_id": "s",
        }])
        with pytest.raises(FileNotFoundError) as excinfo:
            run_benchmark(FakeDetector(), manifest, "test", tmp_path / "out", "fake")
        assert "gone" in str(excinfo.value)
        assert "missing.wav" in str(excinfo.value)

    def test_ragged_trace_raises(self, tmp_path):
        rows, manifest = build_corpus(tmp_path)
        bad = FakeDetector(FakeTrace([1.0, 2.0], [0.5], [True, False]))
        with pytest.raises(RuntimeError, match="ragged trace"):
            run_benchmark(bad, manifest, "test", tmp_path / "out", "fake")

    def test_deterministic_repeat(self, tmp_path):
        rows, manifest = build_corpus(tmp_path)
        a = run_benchmark(FakeDetector(), manifest, "test", tmp_path / "a", "fake")
        b = run_benchmark(FakeDetector(), manifest, "test", tmp_path / "b", "fake")
        assert a.read_bytes() == b.read_bytes()

    def test_raw_operating_point_uses_raw_decisions(self, tmp_path):
        """ML clips are shorter than its vote window: raw blocks must be scoreable."""
        rows, manifest = build_corpus(tmp_path)
        # system vote never fires, raw per-block fires on both clips
        trace = FakeTrace(
            [1.5, 2.5, 3.5],
            [0.9, 0.3, 0.8],
            [False, False, False],
            raw_decisions=[True, False, True],
        )
        default_csv = run_benchmark(
            FakeDetector(trace), manifest, "test", tmp_path / "out", "fake"
        )
        raw_csv = run_benchmark(
            FakeDetector(trace), manifest, "test", tmp_path / "out", "fake",
            operating_point="raw",
        )
        assert default_csv.name == "fake_test_default.csv"
        assert raw_csv.name == "fake_test_raw.csv"

        default = {r["item_id"]: r for r in _read_csv(default_csv)}
        raw = {r["item_id"]: r for r in _read_csv(raw_csv)}
        assert default["s_clip"]["pred"] == "0"
        assert raw["s_clip"]["pred"] == "1"
        assert raw["s_clip"]["operating_point"] == "raw"
        assert default["s_clip"]["operating_point"] == "default"

    def test_raw_operating_point_without_raw_decisions_falls_back(self, tmp_path):
        rows, manifest = build_corpus(tmp_path)
        trace = FakeTrace([1.5, 2.5, 3.5], [0.9, 0.3, 0.8], [False, True, True])
        raw_csv = run_benchmark(
            FakeDetector(trace), manifest, "test", tmp_path / "out", "fake",
            operating_point="raw",
        )
        raw = {r["item_id"]: r for r in _read_csv(raw_csv)}
        assert raw["s_stream"]["pred"] == "1"


class TestResolveAudioPath:
    def test_relative_to_corpus_dir(self, tmp_path):
        rows, manifest = build_corpus(tmp_path)
        assert resolve_audio_path(rows[0], manifest) == (
            tmp_path / "processed" / "siren" / "s_clip.wav"
        ).resolve()

    def test_audio_root_override(self, tmp_path):
        rows, manifest = build_corpus(tmp_path)
        hit = resolve_audio_path(rows[0], manifest, audio_root=tmp_path / "processed")
        assert hit.is_file()


class TestSummarise:
    def _run(self, tmp_path, trace):
        rows, manifest = build_corpus(tmp_path)
        csv_path = run_benchmark(FakeDetector(trace), manifest, "test", tmp_path / "out", "fake")
        return summarise(csv_path, manifest_path=manifest)

    def test_keys_and_plain_types(self, tmp_path):
        s = self._run(tmp_path, FakeTrace([1.0], [0.8], [True]))
        assert set(s) == {
            "n_items", "overall", "by_mode", "by_snr", "by_siren_type",
            "by_noise_type", "n_false_alarms", "noise_hours",
            "false_alarms_per_hour", "latency",
        }
        json.dumps(s)  # must be JSON-serialisable without a custom encoder
        assert not any(isinstance(v, (np.generic, np.ndarray)) for v in s.values())

    def test_overall_excludes_noise_stream(self, tmp_path):
        # Fires on everything: siren hit (TP=2), noise clip FP=1, noise stream not scored
        s = self._run(tmp_path, FakeTrace([1.0], [0.8], [True]))
        assert s["overall"]["recall"] == 1.0
        # TP=2 (s_clip, s_stream), FP=1 (n_clip) -> precision 2/3
        assert s["overall"]["precision"] == pytest.approx(2 / 3)
        # noise_stream metrics live under by_mode only
        assert s["by_mode"]["noise_stream"]["precision"] == 0.0
        assert s["n_false_alarms"] == 1

    def test_false_alarms_per_hour(self, tmp_path):
        s = self._run(tmp_path, FakeTrace([1.0], [0.8], [True]))
        # one 12 s noise stream, one false alarm: 1 / (12/3600) = 300 /h
        assert s["noise_hours"] == pytest.approx(12.0 / 3600.0)
        assert s["false_alarms_per_hour"] == pytest.approx(300.0)

    def test_no_false_alarms_when_trace_silent_on_noise(self, tmp_path):
        # Trace fires only on times it is given; silent trace -> nothing detected
        s = self._run(tmp_path, FakeTrace([1.0], [0.2], [False]))
        assert s["n_false_alarms"] == 0
        assert s["false_alarms_per_hour"] == 0.0
        assert s["overall"]["recall"] == 0.0
        assert s["latency"]["n"] == 0

    def test_latency_stats_from_detected_streams(self, tmp_path):
        s = self._run(tmp_path, FakeTrace([2.5], [0.9], [True]))
        assert s["latency"]["n"] == 1
        assert s["latency"]["mean"] == pytest.approx(0.5)

    def test_by_siren_type_counts_positive_rows_only(self, tmp_path):
        """Noise clips have no siren_type; they must not create an 'unknown' bucket."""
        s = self._run(tmp_path, FakeTrace([1.0], [0.8], [True]))
        assert "unknown" not in s["by_siren_type"]
        assert set(s["by_siren_type"]) == {"wail"}
        # two siren rows (clip + stream), both detected -> recall 1.0
        assert s["by_siren_type"]["wail"]["recall"] == 1.0

    def test_missing_manifest_leaves_fa_none(self, tmp_path):
        # no manifest reachable from the CSV directory -> no fabricated zero
        rows, manifest = build_corpus(tmp_path)
        csv_path = run_benchmark(
            FakeDetector(FakeTrace([1.0], [0.8], [True])),
            manifest, "test", tmp_path / "elsewhere" / "deep", "fake",
        )
        # explicit non-existent manifest overrides the directory search
        s = summarise(csv_path, manifest_path=tmp_path / "missing.jsonl")
        assert s["noise_hours"] is None
        assert s["false_alarms_per_hour"] is None
        assert s["n_false_alarms"] == 1


def test_load_manifest_rejects_bad_json(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"item_id": "a"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_manifest(bad)
