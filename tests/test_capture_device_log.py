"""Progress reporting of the serial recorder (no board needed)."""

from __future__ import annotations

import re

import pytest

pytest.importorskip("serial")

from scripts.capture_device_log import BENCH_BLOCKS, bench_percent, render_bar  # noqa: E402
from withoutml.paths import REPO_ROOT  # noqa: E402


def test_percent_follows_the_benchmark_index() -> None:
    line = "RP_PERF bench env=ml idx=49 kind=ml_block us=85000 rms=0 score=0 decision=1"
    assert bench_percent(line) == 50
    assert bench_percent("I (312) rescuepulse: I2S Init: OK") is None


def test_bar_is_full_only_at_100_percent() -> None:
    assert render_bar(50).count("█") == render_bar(50).count("░")
    assert "░" not in render_bar(100)
    assert "░" in render_bar(99)


def test_block_count_matches_the_firmware() -> None:
    main_c = (REPO_ROOT / "firmware" / "src" / "main.c").read_text(encoding="utf-8")
    assert int(re.search(r"#define RP_PERF_BENCH_BLOCKS (\d+)", main_c)[1]) == BENCH_BLOCKS


def test_board_is_found_by_usb_id_whatever_its_port_number(tmp_path) -> None:
    from scripts.capture_device_log import find_port

    assert find_port(tmp_path) is None
    (tmp_path / "usb-Other_Device-if00").symlink_to("/dev/ttyUSB7")
    assert find_port(tmp_path) is None
    uart = tmp_path / "usb-1a86_USB_Serial-if00-port0"  # the board's second socket
    uart.symlink_to("/dev/ttyUSB0")
    assert find_port(tmp_path) == str(uart)
    board = tmp_path / "usb-Espressif_USB_JTAG_serial_debug_unit_AA-if00"
    board.symlink_to("/dev/ttyACM1")
    assert find_port(tmp_path) == str(board)
