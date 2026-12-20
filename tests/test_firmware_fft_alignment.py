"""FFT buffers must be aligned, or the ESP32-S3 silently computes garbage.

``dsps_fft2r_fc32`` uses ``ee.ldf.64.ip``/``ee.stf.64.ip`` on the S3, which
round the address down to 8 bytes. A plain ``static float`` buffer is only
4-byte aligned, so the linker decides whether the MFCCs are right.
"""

from __future__ import annotations

import re

import pytest

from withoutml.paths import REPO_ROOT

SRC = REPO_ROOT / "firmware" / "src"


@pytest.mark.parametrize("name", ["mfcc.c", "siren_dsp.c"])
def test_fft_buffers_are_16_byte_aligned(name: str) -> None:
    source = (SRC / name).read_text(encoding="utf-8")
    buffers = set(re.findall(r"dsps_fft2r_fc32\((\w+)\s*,", source))
    assert buffers
    for buffer in buffers:
        declaration = re.search(rf"^static float {buffer}\[[^;]*;", source, re.M)
        assert declaration, f"{buffer} is not a static float array"
        assert "__attribute__((aligned(16)))" in declaration[0], declaration[0]
