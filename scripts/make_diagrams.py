#!/usr/bin/env python3
"""Draw the ML and DSP block diagrams used in the README.

DSP settings come from ``firmware/src/dsp_params.h`` and the shared settings from
``firmware/src/main.c``. The remaining text describes ``mfcc.c``, ``siren_dsp.c``
and the layers of the shipped model; update it here if those change.

Usage:
    python scripts/make_diagrams.py
"""

from __future__ import annotations

import re
from html import escape
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "firmware" / "src"
OUT = REPO / "docs" / "diagrams"

INK, MUTED, SHARED = "#1a1a1a", "#555555", "#f1f1f1"
W, GAP, LEFT = 196, 32, 24  # column width, gap, left margin
WIDTH = 2 * LEFT + 4 * W + 3 * GAP


def defines(name: str) -> dict[str, float]:
    text = (SRC / name).read_text(encoding="utf-8")
    pairs = re.findall(r"^#define\s+(\w+)\s+(-?\d+(?:\.\d+)?)f?\b", text, re.M)
    return {k: float(v) for k, v in pairs}


def col(i: int) -> int:
    return LEFT + i * (W + GAP)


class Diagram:
    def __init__(self, title: str, desc: str, accent: str, tint: str) -> None:
        self.title, self.desc, self.accent, self.tint = title, desc, accent, tint
        self.parts: list[str] = []

    def text(self, x, y, s, size=12, weight="normal", fill=INK, anchor="start") -> None:
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def box(self, x, y, w, h, head, lines=(), out="", own=False) -> None:
        fill, stroke = (self.tint, self.accent) if own else (SHARED, MUTED)
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}"/>'
        )
        self.text(x + 10, y + 20, head, 13.5, "bold")
        for i, line in enumerate(lines):
            self.text(x + 10, y + 39 + 16 * i, line)
        if out:
            self.parts.append(f'<path d="M{x} {y + h - 24}H{x + w}" stroke="{stroke}"/>')
            self.text(x + 10, y + h - 8, out, 12, fill=MUTED)

    def arrow(self, *points) -> None:
        path = "M" + "L".join(f"{x} {y}" for x, y in points)
        self.parts.append(
            f'<path d="{path}" fill="none" stroke="{INK}" stroke-width="1.5" marker-end="url(#a)"/>'
        )

    def link(self, x, y) -> None:
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="10" fill="#fff" stroke="{INK}"/>')
        self.text(x, y + 4, "A", 12, "bold", anchor="middle")

    def next_row(self, y_from, y_to, y_mid) -> None:
        x = col(3) + W / 2
        self.arrow((x, y_from), (x, y_mid), (col(0) + W / 2, y_mid), (col(0) + W / 2, y_to))

    def save(self, path: Path, height: int) -> None:
        body = "\n".join(self.parts)
        path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
            f'width="{WIDTH}" height="{height}" role="img" '
            f'font-family="Helvetica, Arial, sans-serif">\n'
            f"<title>{escape(self.title)}</title>\n<desc>{escape(self.desc)}</desc>\n"
            '<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" '
            f'markerHeight="6" orient="auto">'
            f'<path d="M0 0L8 4L0 8z" fill="{INK}"/></marker></defs>\n'
            f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>\n{body}\n</svg>\n',
            encoding="utf-8",
        )


def shared_input(d: Diagram, m: dict[str, float]) -> None:
    n = int((64 - 1) * 256 + 512)
    d.text(LEFT, 26, d.title, 17, "bold")
    x = WIDTH - LEFT - 330
    d.parts.append(
        f'<rect x="{x}" y="14" width="14" height="14" fill="{SHARED}" stroke="{MUTED}"/>'
    )
    d.text(x + 20, 26, "Same in both firmwares")
    d.parts.append(
        f'<rect x="{x + 180}" y="14" width="14" height="14" fill="{d.tint}" stroke="{d.accent}"/>'
    )
    d.text(x + 200, 26, "Only in this one")
    d.box(
        col(0),
        48,
        W,
        112,
        "Two INMP441 mics",
        ["I2S, 16 kHz, stereo", "24-bit data, top 16 bits used"],
        "left + right audio",
    )
    d.box(
        col(1),
        48,
        W,
        112,
        "Capture (core 0)",
        ["FreeRTOS task fills two", "buffers in turn"],
        f"{n:,} samples = 1.04 s block",
    )
    d.box(
        col(2),
        48,
        W,
        112,
        "Loudness gate (core 1)",
        [f"Both mics below {m['RMS_THRESHOLD']:g} RMS:", "skip block, restart the vote"],
        "loud blocks only",
    )
    d.box(col(3), 48, W, 48, "Louder mic", ["one channel to the detector"])
    d.box(col(3), 112, W - 40, 48, "Direction finding", ["L/R cross-correlation"])
    d.arrow((col(3) + W - 40, 136), (col(3) + W - 20, 136))
    d.link(col(3) + W - 10, 136)
    d.arrow((col(0) + W, 104), (col(1), 104))
    d.arrow((col(1) + W, 104), (col(2), 104))
    d.arrow((col(2) + W, 104), (col(2) + W + 16, 104), (col(2) + W + 16, 72), (col(3), 72))
    d.arrow((col(2) + W, 104), (col(2) + W + 16, 104), (col(2) + W + 16, 136), (col(3), 136))


def leave_input(d: Diagram, y_to: int) -> None:
    """From the louder-mic box, down the right margin, to the first detector block."""
    x = WIDTH - 9
    y = 176
    d.arrow((col(3) + W, 72), (x, 72), (x, y), (col(0) + W / 2, y), (col(0) + W / 2, y_to))


def shared_output(d: Diagram, y: int, m: dict[str, float]) -> None:
    need, of = int(m["VOTE_THRESH"]), int(m["VOTE_WINDOWS"])
    d.box(
        col(0),
        y,
        W,
        96,
        f"{need}-of-{of} vote",
        [f"Counts {of} blocks (4.16 s),", "then starts again"],
        f"siren if {need} or more agree",
    )
    d.box(
        col(1),
        y,
        W,
        96,
        "Result",
        ["SIREN or NO SIREN,", "with left, centre or right"],
        "after 4 loud blocks in a row",
    )
    d.box(col(2) + 20, y, 2 * W + GAP - 20, 40, "TFT screen  (ST7735S, SPI)")
    d.box(col(2) + 20, y + 56, 2 * W + GAP - 20, 40, "Traffic lights  (FreeRTOS queue, GPIO)")
    d.arrow((col(0) + W, y + 48), (col(1), y + 48))
    x0, xm, x1 = col(1) + W, col(1) + W + 26, col(2) + 20
    d.arrow((x0, y + 48), (xm, y + 48), (xm, y + 20), (x1, y + 20))
    d.arrow((x0, y + 48), (xm, y + 48), (xm, y + 76), (x1, y + 76))
    d.link(col(1) + W / 2, y + 122)
    d.arrow((col(1) + W / 2, y + 112), (col(1) + W / 2, y + 96))
    d.text(col(1) + W / 2 + 18, y + 126, "direction, from the first row", 12, fill=MUTED)


def ml(m: dict[str, float]) -> None:
    d = Diagram(
        "ML firmware: INT8 neural network",
        "Audio blocks become a 64 by 13 MFCC table, a small INT8 CNN scores it, and three "
        "of four blocks must agree.",
        "#257de0",
        "#e9f2fd",
    )
    shared_input(d, m)
    y = 196
    leave_input(d, y)
    d.box(
        col(0),
        y,
        W,
        112,
        "Pre-emphasis",
        ["Boosts high frequencies", "y[n] = x[n] - 0.97 x[n-1]"],
        "16,640 samples",
        True,
    )
    d.box(
        col(1),
        y,
        W,
        112,
        "Window + FFT",
        ["Hamming, 512 points,", "a frame every 256 samples"],
        "64 frames x 257 bins",
        True,
    )
    d.box(
        col(2),
        y,
        W,
        112,
        "Mel filter bank",
        ["40 bands, 20 to 8000 Hz,", "in dB, 80 dB range"],
        "64 x 40",
        True,
    )
    d.box(col(3), y, W, 112, "DCT", ["Keeps 13 coefficients", "per frame (MFCC)"], "64 x 13", True)
    for i in range(3):
        d.arrow((col(i) + W, y + 56), (col(i + 1), y + 56))
    y2 = 348
    d.next_row(y + 112, y2, 328)
    d.box(
        col(0),
        y2,
        W,
        130,
        "Scale to INT8",
        ["Training mean and spread", "per coefficient, then", "quantise"],
        "832 int8 values",
        True,
    )
    wide = 2 * W + GAP
    d.box(
        col(1),
        y2,
        wide,
        130,
        "CNN  (TensorFlow Lite Micro, 108 KB)",
        [
            "Conv1D 64, kernel 3   >  max-pool 2",
            "Conv1D 128, kernel 3  >  max-pool 2",
            "Conv1D 128, kernel 3  >  average over time",
            "Dense 64  >  Dense 2  >  softmax",
        ],
        "",
        True,
    )
    d.text(col(1) + 10, y2 + 118, "out: noise score, siren score", 12, fill=MUTED)
    d.box(
        col(3),
        y2,
        W,
        130,
        "Confidence check",
        ["Siren score must win", f"and be at least {m['CONF_THRESHOLD']:g}"],
        "1 siren vote or none",
        True,
    )
    d.arrow((col(0) + W, y2 + 65), (col(1), y2 + 65))
    d.arrow((col(1) + wide, y2 + 65), (col(3), y2 + 65))
    y3 = 518
    d.next_row(y2 + 130, y3, 498)
    shared_output(d, y3, m)
    d.save(OUT / "ml_path.svg", y3 + 144)


def dsp(m: dict[str, float], p: dict[str, float]) -> None:
    q = {k.removeprefix("RP_DSP_"): v for k, v in p.items()}
    frames = int((16640 - q["FRAME_SIZE"]) // q["HOP_SIZE"]) + 1
    hop_ms = 1000 * q["HOP_SIZE"] / q["SAMPLE_RATE"]
    d = Diagram(
        "DSP firmware: hand-written rules",
        "Each 10 ms frame is scored on harmonics, peak strength and band energy; a siren "
        "also needs a sliding pitch, and three of four blocks must agree.",
        "#f47230",
        "#fef0e8",
    )
    shared_input(d, m)
    y = 196
    leave_input(d, y)
    d.box(
        col(0),
        y,
        W,
        152,
        "Window + FFT",
        [f"Hann, {q['FRAME_SIZE']:.0f} points,", f"a frame every {hop_ms:.0f} ms"],
        f"{frames} frames x 257 bins",
        True,
    )
    wide = 2 * W + GAP
    rows = [
        (
            "Harmonic comb  (weight 0.5)",
            f"{q['HARMONICS']:.0f} harmonics minus the gaps between them, "
            f"pitch {q['F0_MIN_HZ']:.0f} to {q['F0_MAX_HZ']:.0f} Hz",
        ),
        (
            "Peak above noise  (weight 0.3)",
            f"0 at {q['SNR_MIN_DB']:.0f} dB, full score at {q['SNR_REF_DB']:.0f} dB",
        ),
        (
            "Share of energy in band  (weight 0.2)",
            f"{q['BAND_LOW_HZ']:.0f} to {q['BAND_HIGH_HZ']:.0f} Hz",
        ),
    ]
    xm = col(0) + W + 16
    xe = col(1) + wide
    for i, (head, line) in enumerate(rows):
        yy = y + 52 * i
        d.box(col(1), yy, wide, 48, head, [line], "", True)
        mid = yy + 24
        d.arrow((col(0) + W, y + 76), (xm, y + 76), (xm, mid), (col(1), mid))
        d.arrow((xe, mid), (xe + 16, mid), (xe + 16, y + 76), (col(3), y + 76))
    d.box(
        col(3),
        y,
        W,
        152,
        "Frame score",
        [
            "Weighted sum of the three,",
            "from 0 to 1.",
            f"Zero if frame is below {q['RMS_MIN']:g}",
            "RMS",
        ],
        "score + pitch per frame",
        True,
    )
    y2 = 388
    x = col(3) + W / 2
    d.arrow((x, y + 152), (x, 368), (9, 368), (9, y2 + 26), (col(0), y2 + 26))
    d.arrow((x, y + 152), (x, 368), (9, 368), (9, y2 + 90), (col(0), y2 + 90))
    d.box(
        col(0),
        y2,
        wide,
        52,
        "Smoothing",
        [f"Running average of the score, {q['EMA_ALPHA']:.0%} new per frame"],
        "",
        True,
    )
    d.box(
        col(0),
        y2 + 62,
        wide,
        68,
        "Pitch-glide gate",
        [
            f"Opens when the tracked pitch slides {q['MIN_GLIDE_HZ']:.0f} Hz or more,",
            f"then stays open {q['GLIDE_HOLD_FRAMES'] * hop_ms / 1000:.0f} s. Blocks steady tones.",
        ],
        "",
        True,
    )
    xm = col(1) + W + 16
    d.arrow((col(1) + W, y2 + 26), (xm, y2 + 26), (xm, y2 + 65), (col(2), y2 + 65))
    d.arrow((col(1) + W, y2 + 96), (xm, y2 + 96), (xm, y2 + 65), (col(2), y2 + 65))
    d.box(
        col(2),
        y2,
        W,
        130,
        "On / off switch",
        [
            "On: gate open and average",
            f"{q['CONF_ON']:g}+ for {q['SUSTAIN_ON_FRAMES']:.0f} frames",
            "Off: gate shut or below",
            f"{q['CONF_OFF']:g} for {q['SUSTAIN_OFF_FRAMES']:.0f} frames",
        ],
        "on or off, per frame",
        True,
    )
    d.box(
        col(3),
        y2,
        W,
        130,
        "Block decision",
        ["Siren if any frame in", "the block is on"],
        "1 siren vote or none",
        True,
    )
    d.arrow((col(2) + W, y2 + 65), (col(3), y2 + 65))
    y3 = 558
    d.next_row(y2 + 130, y3, 538)
    shared_output(d, y3, m)
    d.save(OUT / "dsp_path.svg", y3 + 144)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    shared = defines("main.c")
    ml(shared)
    dsp(shared, defines("dsp_params.h"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
