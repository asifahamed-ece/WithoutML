"""Compile the real firmware detector on the host and compare it with Python.

Only ESP-IDF/ESP-DSP headers are replaced (``tests/host_c``); the code under
test is ``firmware/src/siren_dsp.c`` with the generated ``dsp_params.h``.
"""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from withoutml.corpus import make_synthetic_siren
from withoutml.dsp_detector import DspConfig, DspDetector
from withoutml.paths import REPO_ROOT

SR = 16000
SRC = REPO_ROOT / "firmware" / "src"
STUBS = Path(__file__).resolve().parent / "host_c"


@pytest.fixture(scope="module")
def c_detector(tmp_path_factory) -> ctypes.CDLL:
    gcc = shutil.which("gcc") or shutil.which("cc")
    if gcc is None:
        pytest.skip("no host C compiler")
    lib = tmp_path_factory.mktemp("dsp") / "siren_dsp.so"
    subprocess.run(
        [gcc, "-O2", "-shared", "-fPIC", f"-I{STUBS}", f"-I{SRC}",
         str(SRC / "siren_dsp.c"), "-o", str(lib), "-lm"],
        check=True,
    )
    dll = ctypes.CDLL(str(lib))
    dll.siren_dsp_process.restype = ctypes.c_bool
    return dll


def _c_config(cfg: DspConfig) -> ctypes.Structure:
    """``siren_dsp_config_t`` built from the struct declaration in the header."""
    header = (SRC / "siren_dsp.h").read_text(encoding="utf-8")
    body = re.search(r"typedef struct \{(.*?)\} siren_dsp_config_t;", header, re.S)[1]
    ctype = {"int": ctypes.c_int, "float": ctypes.c_float}
    fields = re.findall(r"^\s*(int|float)\s+(\w+);", body, re.M)

    class Config(ctypes.Structure):
        _fields_ = [(name, ctype[kind]) for kind, name in fields]

    return Config(**{name: getattr(cfg, name) for _, name in fields})


def _run_c(
    dll: ctypes.CDLL, pcm: np.ndarray, cfg: DspConfig | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """One 512-sample frame per call, so every frame's output is visible."""
    dll.siren_dsp_init(None if cfg is None else ctypes.byref(_c_config(cfg)))
    score, f0, frames = ctypes.c_float(), ctypes.c_float(), ctypes.c_int()
    scores, decisions = [], []
    for start in range(0, pcm.size - 512 + 1, 160):
        frame = np.ascontiguousarray(pcm[start : start + 512])
        on = dll.siren_dsp_process(
            frame.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), 512,
            ctypes.byref(score), ctypes.byref(f0), ctypes.byref(frames),
        )
        assert frames.value == 1
        scores.append(score.value)
        decisions.append(on)
    return np.array(scores), np.array(decisions)


def _signals() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    noise = 0.1 * rng.standard_normal(2 * SR)
    wail = np.asarray(make_synthetic_siren("wail", 2.0, SR, rng), dtype=float)
    wail = 0.2 * wail / np.sqrt(np.mean(wail**2))
    silence = np.zeros(SR // 4)
    t = np.arange(2 * SR) / SR
    horn = sum(np.sin(2 * np.pi * f * h * t) / h for f in (400, 500) for h in range(1, 8))
    return {
        "horn_in_noise": 0.05 * horn + 0.3 * noise,
        "noise": noise,
        "wail": wail,
        "wail_in_noise": wail + noise,
        # Exercises the quiet reset between two loud sections.
        "wail_silence_wail": np.concatenate([wail, silence, wail]),
    }


@pytest.mark.parametrize("name", sorted(_signals()))
def test_firmware_matches_python_detector(c_detector, name: str) -> None:
    pcm = np.clip(np.rint(_signals()[name] * 32768.0), -32768, 32767).astype(np.int16)
    trace = DspDetector.from_params().process_stream(pcm / 32768.0, sr=SR)
    scores, decisions = _run_c(c_detector, pcm)
    np.testing.assert_allclose(scores, trace.scores, atol=2e-3)
    np.testing.assert_array_equal(decisions, trace.decisions)


def test_smoothing_restarts_from_zero_after_silence(c_detector) -> None:
    """Re-detection after a quiet gap must take as long in C as in Python."""
    wail = _signals()["wail"]
    pcm = np.concatenate([wail, np.zeros(SR // 4), wail])
    pcm = np.clip(np.rint(pcm * 32768.0), -32768, 32767).astype(np.int16)
    # Slow smoothing and no F0 gate, so the EMA alone decides the delay.
    cfg = DspConfig(ema_alpha=0.05, conf_on=0.4, gate_steady_tones=False)
    trace = DspDetector(cfg).process_stream(pcm / 32768.0, sr=SR)
    _, decisions = _run_c(c_detector, pcm, cfg)
    resume = (wail.size + SR // 4) // 160
    assert trace.decisions[resume:].any()
    assert np.argmax(decisions[resume:]) == np.argmax(trace.decisions[resume:])
