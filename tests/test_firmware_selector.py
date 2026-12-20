"""Static consistency checks for the derived firmware tree.

These tests do not compile the firmware (that needs a toolchain and is
done by ``pio run``); they assert the invariants that a review would
otherwise have to check by eye:

* both PlatformIO envs exist with the right selector define,
* ``main.c`` keeps the upstream ML path byte-identical inside its guard,
* ``siren_dsp.{c,h}`` mirror the host detector constants and rules,
* no dynamic allocation in the DSP path,
* ``dsp_params.h`` is generated, not hand-edited.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

FIRMWARE = Path(__file__).resolve().parent.parent / "firmware"
SRC = FIRMWARE / "src"
MAIN_C = SRC / "main.c"
MAIN_UPSTREAM = SRC / "main.c.upstream"
SIREN_C = SRC / "siren_dsp.c"
SIREN_H = SRC / "siren_dsp.h"
PLATFORMIO = FIRMWARE / "platformio.ini"
PARAMS_H = SRC / "dsp_params.h"


def _read(path: Path) -> str:
    assert path.exists(), f"{path} is missing"
    return path.read_text(encoding="utf-8")


def _env_block(ini: str, name: str) -> str:
    pattern = rf"^\[env:{re.escape(name)}\](.*?)(?=^\[|\Z)"
    match = re.search(pattern, ini, re.S | re.M)
    assert match, f"missing [env:{name}] in platformio.ini"
    return match.group(1)


# ---------------------------------------------------------------------------
# PlatformIO environments
# ---------------------------------------------------------------------------


def test_both_envs_exist_with_selector_defines() -> None:
    ini = _read(PLATFORMIO)

    ml = _env_block(ini, "edgehax_esp32s3_pro_ml")
    dsp = _env_block(ini, "edgehax_esp32s3_pro_dsp")

    assert "-DCONFIG_RP_DETECTOR_ML=1" in ml, "ML env must define CONFIG_RP_DETECTOR_ML=1"
    assert "CONFIG_RP_DETECTOR_DSP" not in ml, "ML env must not define the DSP selector"

    assert "-DCONFIG_RP_DETECTOR_DSP=1" in dsp, "DSP env must define CONFIG_RP_DETECTOR_DSP=1"
    assert "CONFIG_RP_DETECTOR_ML" not in dsp, "DSP env must not define the ML selector"

    for block in (ml, dsp):
        assert "board = lolin_s3_pro" in block
        assert "framework = espidf" in block
        assert "-DBOARD_HAS_PSRAM" in block


def test_siren_dsp_is_registered_in_component_cmake() -> None:
    cmake = _read(SRC / "CMakeLists.txt")
    assert "siren_dsp.c" in cmake, "src/CMakeLists.txt must compile siren_dsp.c"
    assert "esp-dsp" in cmake, "esp-dsp must be a component requirement"


# ---------------------------------------------------------------------------
# main.c selector
# ---------------------------------------------------------------------------


def test_main_c_has_balanced_selector_guards() -> None:
    content = _read(MAIN_C)
    ml_open = content.count("#ifdef CONFIG_RP_DETECTOR_ML")
    ml_close = content.count("#endif /* CONFIG_RP_DETECTOR_ML */")
    dsp_open = content.count("#ifdef CONFIG_RP_DETECTOR_DSP")
    dsp_close = content.count("#endif /* CONFIG_RP_DETECTOR_DSP */")
    assert ml_open == ml_close, f"unbalanced ML guards: {ml_open} open / {ml_close} close"
    assert dsp_open == dsp_close, f"unbalanced DSP guards: {dsp_open} open / {dsp_close} close"
    assert ml_open >= 1 and dsp_open >= 1


def _ml_blocks(content: str) -> str:
    """Concatenate the bodies of every ML-guarded region."""
    parts = re.findall(
        r"#ifdef CONFIG_RP_DETECTOR_ML(.*?)#endif /\* CONFIG_RP_DETECTOR_ML \*/",
        content,
        re.S,
    )
    assert parts, "no CONFIG_RP_DETECTOR_ML guarded block found"
    return "\n".join(parts)


def test_ml_path_matches_upstream_exactly() -> None:
    """The ML inference task must be the upstream code, unchanged."""
    main = _read(MAIN_C)
    upstream = _read(MAIN_UPSTREAM)

    body = _ml_blocks(main)

    # The upstream inference_task body, verbatim, must appear inside a guard.
    up_start = upstream.index("static void inference_task(void *arg)")
    up_end = upstream.index("/* ------------------------------------------------------------------ */\n/*  app_main")
    up_task = upstream[up_start:up_end].rstrip()

    assert up_task in body, (
        "the ML inference_task in main.c differs from the pinned upstream copy"
    )


def test_ml_constants_unchanged() -> None:
    main = _read(MAIN_C)
    upstream = _read(MAIN_UPSTREAM)
    for macro in (
        "N_SAMPLES",
        "VOTE_WINDOWS",
        "VOTE_THRESH",
        "RMS_THRESHOLD",
        "CONF_THRESHOLD",
    ):
        pattern = rf"#define\s+{macro}\s+[^\n/]+"
        m_main = re.search(pattern, main)
        m_up = re.search(pattern, upstream)
        assert m_main and m_up, f"{macro} not found"
        assert m_main.group().strip() == m_up.group().strip(), (
            f"{macro} changed: {m_main.group()!r} vs {m_up.group()!r}"
        )


def test_selector_covers_init_and_task_creation() -> None:
    """app_main must init and start the detector selected at compile time."""
    content = _read(MAIN_C)
    app_main = content[content.index("void app_main(void)") :]

    ml_init = re.search(
        r"#ifdef CONFIG_RP_DETECTOR_ML(.*?)#endif", app_main, re.S
    )
    assert ml_init, "app_main must guard the ML init with CONFIG_RP_DETECTOR_ML"
    assert "mfcc_init()" in ml_init.group(1)
    assert "inference_init()" in ml_init.group(1)

    dsp_init = re.search(
        r"#ifdef CONFIG_RP_DETECTOR_DSP(.*?)#endif", app_main, re.S
    )
    assert dsp_init, "app_main must guard the DSP init with CONFIG_RP_DETECTOR_DSP"
    assert "siren_dsp_init(NULL)" in dsp_init.group(1)

    assert "inference_task_dsp" in app_main


# ---------------------------------------------------------------------------
# siren_dsp.c / .h mirror the host detector
# ---------------------------------------------------------------------------


def test_siren_dsp_uses_esp_dsp_fft() -> None:
    content = _read(SIREN_C)
    assert "dsps_fft2r_fc32" in content
    assert "dsps_bit_rev_fc32" in content
    assert "dsps_fft2r_init_fc32" in content


def test_siren_dsp_has_no_dynamic_allocation() -> None:
    content = _read(SIREN_C) + _read(SIREN_H)
    for banned in ("malloc(", "calloc(", "realloc(", "free(", "pvPortMalloc"):
        assert banned not in content, f"dynamic allocation {banned!r} found"


def test_siren_dsp_uses_periodic_hann() -> None:
    content = _read(SIREN_C)
    # periodic Hann: 2*pi*i/n (N denominator), not 2*pi*i/(n-1)
    assert "2.0f * DSP_PI * (float)i / (float)n" in content
    assert "(float)(n - 1)" not in content


def test_siren_dsp_matches_host_thresholds() -> None:
    """The C detector must carry the same decision thresholds as DspConfig."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from withoutml.dsp_detector import DspConfig

    cfg = DspConfig()
    header = _read(SIREN_H)
    c_src = _read(SIREN_C)

    defaults = {
        "RP_DSP_SAMPLE_RATE": cfg.sample_rate,
        "RP_DSP_FRAME_SIZE": cfg.frame_size,
        "RP_DSP_HOP_SIZE": cfg.hop_size,
        "RP_DSP_HARMONICS": cfg.harmonics,
        "RP_DSP_SUSTAIN_ON_FRAMES": cfg.sustain_on_frames,
        "RP_DSP_SUSTAIN_OFF_FRAMES": cfg.sustain_off_frames,
        "RP_DSP_GLIDE_HOLD_FRAMES": cfg.glide_hold_frames,
    }
    for macro, expected in defaults.items():
        match = re.search(rf"#define\s+{macro}\s+([0-9.]+)f?", header)
        assert match, f"{macro} missing from siren_dsp.h"
        assert int(float(match.group(1))) == int(expected), (
            f"{macro} = {match.group(1)} but host DspConfig has {expected}"
        )

    # Same confidence weighting as extract_frame_features().
    assert "0.5f * harm_term + 0.3f * snr_term + 0.2f * band_term" in c_src
    assert "(out->band_ratio - 0.35f) / 0.20f" in c_src


@pytest.mark.parametrize("detector", ["ml", "dsp"])
def test_perf_env_only_adds_instrumentation(detector: str) -> None:
    """Timing builds must use the same settings as the build they measure."""
    base = f"edgehax_esp32s3_pro_{detector}"
    block = _env_block(_read(PLATFORMIO), f"{base}_perf")
    assert f"extends = env:{base}" in block
    assert "-DRP_PERF" in block
    assert f"sdkconfig_path = sdkconfig.{base}" in block
    flags = re.findall(r"-D\w+", block)
    assert flags == ["-DRP_PERF"]
    # esptool works through either USB socket; esp-builtin needs the native one
    assert "upload_protocol = esptool" in block


def test_serial_output_is_one_line_per_block_not_per_frame() -> None:
    """Printing 100 frames/s at 115200 baud would distort the measurement."""
    assert "RP_PERF" not in _read(SIREN_C)
    assert "printf" not in _read(SIREN_C)


def test_dsp_params_header_is_generated() -> None:
    content = _read(PARAMS_H)
    assert "Auto-generated file. Do not edit by hand." in content
    assert "#pragma once" in content
    assert re.search(r"#define RP_DSP_FRAME_SIZE \d+", content)


@pytest.mark.parametrize("path", ["siren_dsp.c", "siren_dsp.h"])
def test_new_dsp_files_state_their_license(path: str) -> None:
    """New DSP sources must carry their Apache-2.0 provenance note."""
    assert "Apache-2.0" in _read(SRC / path)


def test_derived_from_documents_the_pin() -> None:
    derived = _read(FIRMWARE / "DERIVED_FROM.md")
    assert "4f580a6d646d8baa831073b49fee791f3e9b249f" in derived
    assert "Apache-2.0" in derived
