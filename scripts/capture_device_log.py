#!/usr/bin/env python3
"""Reset the ESP32-S3 and save its serial log until the speed test finishes.

``pio device monitor`` cannot be piped to a file, so this reads the port
directly. It stops at the ``RP_PERF boot`` line that ends the benchmark, or
keeps recording live audio with ``--seconds``. The full log goes to the file;
the screen shows progress, errors and siren detections.

Usage:
    python scripts/capture_device_log.py results/raw/device_ml.txt
    python scripts/capture_device_log.py results/raw/live_ml.txt --seconds 300
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import serial

END_MARKER = "RP_PERF boot"
BENCH_BLOCKS = 100  # RP_PERF_BENCH_BLOCKS in firmware/src/main.c
BAR_WIDTH = 30


def bench_percent(line: str) -> int | None:
    """Progress from a benchmark record, or None for any other line."""
    match = re.search(r"RP_PERF bench .*\bidx=(\d+)", line)
    return min(100, (int(match[1]) + 1) * 100 // BENCH_BLOCKS) if match else None


def render_bar(percent: int) -> str:
    filled = BAR_WIDTH * percent // 100
    return f"[{'█' * filled}{'░' * (BAR_WIDTH - filled)}] {percent:3d}%"


def _show_bar(percent: int) -> None:
    print(f"\r{render_bar(percent)}", end="", flush=True)


def find_port(by_id: Path = Path("/dev/serial/by-id")) -> str | None:
    """Stable name of the board's native USB port, else its USB-UART bridge."""
    if by_id.is_dir():
        for pattern in ("usb-Espressif*", "usb-1a86*", "usb-Silicon_Labs_CP210*"):
            for match in sorted(by_id.glob(pattern)):
                return str(match)
    return None


def _reset(link: serial.Serial) -> None:
    try:
        link.dtr = False  # leave BOOT alone, pulse RESET
        link.rts = True
        time.sleep(0.1)
        link.rts = False
    except OSError:
        print("\nCould not reset the board automatically: tap RESET now.", flush=True)


def capture(port: str | None, out: Path, seconds: float | None, timeout: float) -> bool:
    """Return True when the end marker (or the requested duration) was reached."""
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    limit = timeout  # for the self-test; live recording restarts the clock
    live = False
    link = None
    reset_sent = False
    pending = b""
    with open(out, "w", encoding="utf-8") as log:
        if seconds is not None:
            print("Self-test running, the board is not listening yet. Wait...")
        _show_bar(0)
        while time.monotonic() - start < limit:
            if live:
                _show_bar(int(100 * (time.monotonic() - start) / seconds))
            try:
                if link is None:
                    name = port or find_port()
                    if name is None:
                        raise serial.SerialException("board not connected")
                    link = serial.Serial(name, 115200, timeout=0.5)
                    if not reset_sent:
                        reset_sent = True  # once only, even if the port drops
                        _reset(link)
                pending += link.read(link.in_waiting or 1)
            except (serial.SerialException, OSError):
                # The USB port disappears briefly when the chip resets.
                if link is not None:
                    link.close()
                link = None
                time.sleep(0.3)
                continue
            *lines, pending = pending.split(b"\n")
            for raw in lines:
                line = raw.decode("utf-8", errors="replace").rstrip("\r")
                log.write(line + "\n")
                percent = bench_percent(line)
                if not live and percent is not None:
                    _show_bar(percent)
                elif re.search(r"\bE \(\d+\)|Guru Meditation|SIREN DETECTED", line):
                    print(f"\r{line:<{BAR_WIDTH + 8}}", flush=True)
                if not live and END_MARKER in line:
                    _show_bar(100)
                    if seconds is None:
                        return True
                    print(f"\n\a>>> PLAY THE SOUND NOW: listening for {seconds:g} s")
                    live, start, limit = True, time.monotonic(), seconds
    if live:
        _show_bar(100)
    return live


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="log file to write")
    parser.add_argument("--port", default=None,
                        help="serial port (default: find the ESP32-S3 by its USB name)")
    parser.add_argument("--seconds", type=float, default=None,
                        help="after the self-test, keep recording live audio for this long")
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="give up if the speed test has not finished by then")
    args = parser.parse_args()
    if (args.port or find_port()) is None:
        print("ESP32-S3 not found on USB. Plug it in (a data cable, not charge-only) "
              "and run this again.")
        return 1
    try:
        finished = capture(args.port, args.out, args.seconds, args.timeout)
    except KeyboardInterrupt:
        finished = False
    count = args.out.read_text(encoding="utf-8").count("RP_PERF")
    print(f"\n{'Done' if finished else 'Stopped early'}: {count} RP_PERF lines in {args.out}")
    return 0 if finished and count else 1


if __name__ == "__main__":
    raise SystemExit(main())
