#!/usr/bin/env python3
"""Log the board's serial output with PC timestamps.

Each line is written as ``<unix seconds> <line>`` so that decisions can be
matched to what the PC was playing at that moment.

Usage:
    python scripts/log_serial_timed.py results/raw/music_dsp.log --seconds 900
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import serial
from capture_device_log import find_port


def log(port: str, out: Path, seconds: float) -> int:
    link = serial.Serial()
    link.port, link.baudrate, link.timeout = port, 115200, 0.5
    # On the USB-UART socket, opening the port can still restart the board,
    # so wait for its self-test before playing anything.
    link.dtr = link.rts = False
    link.open()
    end, pending, count = time.time() + seconds, b"", 0
    with open(out, "w", encoding="utf-8") as handle:
        while time.time() < end:
            pending += link.read(link.in_waiting or 1)
            *lines, pending = pending.split(b"\n")
            now = time.time()
            for raw in lines:
                text = raw.decode("utf-8", errors="replace").rstrip("\r")
                handle.write(f"{now:.3f} {text}\n")
                count += 1
            handle.flush()
    link.close()
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--port", default=None)
    args = parser.parse_args()
    port = args.port or find_port()
    if port is None:
        print("ESP32-S3 not found on USB.")
        return 1
    print(f"{log(port, args.out, args.seconds)} lines in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
