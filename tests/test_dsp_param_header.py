"""Tests for scripts/gen_dsp_params_header.py.

Every test uses temporary ``--json`` / ``--out`` paths so the real
``configs/dsp_params.json`` and ``firmware/src/dsp_params.h`` are never
touched.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GENERATOR = PROJECT_ROOT / "scripts" / "gen_dsp_params_header.py"
REAL_JSON = PROJECT_ROOT / "configs" / "dsp_params.json"
REAL_HEADER = PROJECT_ROOT / "firmware" / "src" / "dsp_params.h"

EXPECTED_MACROS = [
    "RP_DSP_SAMPLE_RATE",
    "RP_DSP_FRAME_SIZE",
    "RP_DSP_HOP_SIZE",
    "RP_DSP_RMS_MIN",
    "RP_DSP_BAND_LOW_HZ",
    "RP_DSP_BAND_HIGH_HZ",
    "RP_DSP_F0_MIN_HZ",
    "RP_DSP_F0_MAX_HZ",
    "RP_DSP_HARMONICS",
    "RP_DSP_HARM_REF",
    "RP_DSP_SNR_MIN_DB",
    "RP_DSP_SNR_REF_DB",
    "RP_DSP_PRE_EMPH",
    "RP_DSP_EMA_ALPHA",
    "RP_DSP_CONF_ON",
    "RP_DSP_CONF_OFF",
    "RP_DSP_SUSTAIN_ON_FRAMES",
    "RP_DSP_SUSTAIN_OFF_FRAMES",
    "RP_DSP_GLIDE_HOLD_FRAMES",
    "RP_DSP_MIN_GLIDE_HZ",
    "RP_DSP_GLIDE_MIN_RAW_CONF",
    "RP_DSP_GATE_STEADY_TONES",
]


def _params() -> dict:
    return {
        "sample_rate": 16000,
        "frame_size": 512,
        "hop_size": 160,
        "window": "hann",
        "rms_min": 0.02,
        "band_low_hz": 300.0,
        "band_high_hz": 4000.0,
        "f0_min_hz": 300.0,
        "f0_max_hz": 1800.0,
        "harmonics": 4,
        "harm_ref": 4.5,
        "snr_min_db": 20.0,
        "snr_ref_db": 40.0,
        "pre_emph": 0.0,
        "ema_alpha": 0.35,
        "conf_on": 0.55,
        "conf_off": 0.35,
        "sustain_on_frames": 3,
        "sustain_off_frames": 8,
        "track_keep_ratio": 0.4,
        "track_max_step_bins": 1,
        "track_max_gap_frames": 3,
        "glide_hold_frames": 50,
        "min_glide_hz": 120.0,
        "glide_min_raw_conf": 0.25,
        "gate_steady_tones": True,
        "_meta": {
            "tuned_on": "dev",
            "dev_f1": 0.95,
            "provenance": "scripts/tune_dsp.py",
            "manifest": "corpus/manifests/benchmark_v1.jsonl",
            "timestamp": "2026-12-20T00:00:00+00:00",
        },
    }


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(GENERATOR), *args],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )


def _generate(tmp_path: Path, data: dict | None = None) -> tuple[Path, Path]:
    json_path = _write_json(tmp_path / "dsp_params.json", data or _params())
    out_path = tmp_path / "dsp_params.h"
    result = _run("--json", str(json_path), "--out", str(out_path))
    assert result.returncode == 0, result.stderr
    return json_path, out_path


def test_generator_basic_output(tmp_path: Path) -> None:
    _, out_path = _generate(tmp_path)
    content = out_path.read_text()

    for macro in EXPECTED_MACROS:
        assert f"#define {macro} " in content, f"missing {macro}"

    assert "#define RP_DSP_CONF_ON 0.55f" in content
    assert "#define RP_DSP_CONF_OFF 0.35f" in content
    assert "#define RP_DSP_MIN_GLIDE_HZ 120.0f" in content
    assert "#define RP_DSP_GATE_STEADY_TONES 1" in content
    assert "#define RP_DSP_FRAME_SIZE 512" in content
    assert "#define RP_DSP_SAMPLE_RATE 16000" in content

    assert "tuned_on: dev" in content
    assert "dev_f1: 0.95" in content
    assert "provenance: scripts/tune_dsp.py" in content
    assert "manifest: corpus/manifests/benchmark_v1.jsonl" in content
    assert "timestamp: 2026-12-20T00:00:00+00:00" in content
    assert "#pragma once" in content


def test_bool_false_is_zero(tmp_path: Path) -> None:
    data = _params()
    data["gate_steady_tones"] = False
    _, out_path = _generate(tmp_path, data)
    assert "#define RP_DSP_GATE_STEADY_TONES 0" in out_path.read_text()


def test_float_values_stay_float_literals(tmp_path: Path) -> None:
    """Float-typed fields always carry an f suffix, even for integral values."""
    _, out_path = _generate(tmp_path)
    content = out_path.read_text()
    for macro in (
        "RP_DSP_RMS_MIN",
        "RP_DSP_BAND_LOW_HZ",
        "RP_DSP_BAND_HIGH_HZ",
        "RP_DSP_F0_MIN_HZ",
        "RP_DSP_F0_MAX_HZ",
        "RP_DSP_HARM_REF",
        "RP_DSP_SNR_MIN_DB",
        "RP_DSP_SNR_REF_DB",
        "RP_DSP_EMA_ALPHA",
        "RP_DSP_CONF_ON",
        "RP_DSP_CONF_OFF",
        "RP_DSP_MIN_GLIDE_HZ",
        "RP_DSP_GLIDE_MIN_RAW_CONF",
        "RP_DSP_PRE_EMPH",
    ):
        line = next(l for l in content.splitlines() if l.startswith(f"#define {macro} "))
        value = line.split()[-1]
        assert value.endswith("f"), f"{macro} value {value!r} is not a float literal"


def test_generator_deterministic(tmp_path: Path) -> None:
    json_path, out1 = _generate(tmp_path)
    out2 = tmp_path / "second.h"
    result = _run("--json", str(json_path), "--out", str(out2))
    assert result.returncode == 0, result.stderr
    assert out1.read_bytes() == out2.read_bytes()


def test_check_passes_when_fresh(tmp_path: Path) -> None:
    json_path, out_path = _generate(tmp_path)
    result = _run("--json", str(json_path), "--out", str(out_path), "--check")
    assert result.returncode == 0, result.stderr


def test_check_fails_after_json_mutate(tmp_path: Path) -> None:
    json_path, out_path = _generate(tmp_path)
    data = json.loads(json_path.read_text())
    data["frame_size"] = 256
    _write_json(json_path, data)
    result = _run("--json", str(json_path), "--out", str(out_path), "--check")
    assert result.returncode == 1
    assert "stale" in result.stderr.lower()


def test_check_fails_when_header_missing(tmp_path: Path) -> None:
    json_path = _write_json(tmp_path / "dsp_params.json", _params())
    result = _run(
        "--json", str(json_path), "--out", str(tmp_path / "absent.h"), "--check"
    )
    assert result.returncode == 1


def test_missing_json_exit2(tmp_path: Path) -> None:
    result = _run(
        "--json", str(tmp_path / "missing.json"), "--out", str(tmp_path / "x.h")
    )
    assert result.returncode == 2


def test_missing_field_exit2(tmp_path: Path) -> None:
    data = _params()
    del data["conf_on"]
    json_path = _write_json(tmp_path / "dsp_params.json", data)
    result = _run("--json", str(json_path), "--out", str(tmp_path / "x.h"))
    assert result.returncode == 2
    assert "conf_on" in result.stderr


def test_committed_header_matches_committed_json() -> None:
    """The header in firmware/src must be regenerated from configs/dsp_params.json."""
    if not REAL_JSON.exists() or not REAL_HEADER.exists():
        pytest.skip("tuning output not present")
    result = _run("--json", str(REAL_JSON), "--out", str(REAL_HEADER), "--check")
    assert result.returncode == 0, result.stderr
