#!/usr/bin/env python3
"""Figures and score tables for the ML vs DSP comparison (v2 results).

Uses only measurements from the ESP32-S3: the live board logs
(``results/live/``) and the measured device cost. Writes PNG figures, one PDF
with all of them, and ``results/tables/scores_v2.md``.

Usage:
    PYTHONPATH=src python scripts/make_figures.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from score_music_test import WINDOW_S, assign, parse_log  # noqa: E402

LIVE = REPO / "results" / "live"
OUT = REPO / "results" / "plots" / "v2"
TABLE = REPO / "results" / "tables" / "scores_v2.md"

ML, DSP = "#257de0", "#f47230"  # validated categorical slots 1 and 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
# Left out of the paired music totals: this song paused after 7 s in the DSP run.
MUSIC_EXCLUDED = ("indian classical flute", "Krishna theme flute", "1x")

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "legend.frameon": False,
    }
)


# --------------------------------------------------------------------------- data


def live_votes(name: str) -> list[bool]:
    """Vote decisions from one live recording, after the self-test."""
    text = (LIVE / name).read_text(encoding="utf-8", errors="replace")
    live = text.split("RP_PERF boot", 1)[1]
    return [m == "SIREN DETECTED" for m in re.findall(r"SIREN DETECTED|Background Noise", live)]


def music_counts(detector: str) -> dict:
    schedule = json.loads((LIVE / f"music_{detector}_schedule.json").read_text())
    votes, _ = parse_log(LIVE / f"music_{detector}.txt")
    return dict(assign(votes, schedule, WINDOW_S))


def live_confusion(detector: str) -> dict:
    sirens = live_votes(f"fair_{detector}_ambulance.txt") + live_votes(
        f"fair_{detector}_police.txt"
    )
    traffic = live_votes(f"fair_{detector}_traffic.txt")
    music = {k: v for k, v in music_counts(detector).items() if k != MUSIC_EXCLUDED}
    fp = sum(traffic) + sum(v[0] for v in music.values())
    neg = len(traffic) + sum(v[1] for v in music.values())
    tp = sum(sirens)
    return {"tp": tp, "fn": len(sirens) - tp, "fp": fp, "tn": neg - fp}


def scores(c: dict) -> dict:
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    recall = tp / (tp + fn)
    spec = tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {
        "Recall": recall,
        "Specificity": spec,
        "Precision": precision,
        "F1": f1,
        "Accuracy": (tp + tn) / (tp + fn + fp + tn),
        "Balanced accuracy": (recall + spec) / 2,
        "False-alarm rate": fp / (tn + fp),
    }


# ------------------------------------------------------------------------ helpers


def label_bars(ax, bars, fmt="{:.0f}%", scale=100.0, horizontal=False) -> None:
    for bar in bars:
        value = bar.get_width() if horizontal else bar.get_height()
        text = fmt.format(value * scale if scale != 1 else value)
        if horizontal:
            ax.annotate(
                text,
                (value, bar.get_y() + bar.get_height() / 2),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK,
            )
        else:
            ax.annotate(
                text,
                (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK,
            )


def recessive_grid(ax, axis="y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def footnote(fig, text: str) -> None:
    fig.text(0.01, -0.02, text, fontsize=8, color=INK2, ha="left", va="top", wrap=True)


# ------------------------------------------------------------------------ figures


def fig_confusion(live: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2))
    for ax, det in zip(axes, ("ml", "dsp"), strict=True):
        c = live[det]
        m = np.array([[c["tp"], c["fn"]], [c["fp"], c["tn"]]], dtype=float)
        share = m / m.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                dark = share[i, j] > 0.55
                ax.text(
                    j,
                    i,
                    f"{int(m[i, j])}\n{100 * share[i, j]:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="white" if dark else INK,
                )
        ax.set_xticks([0, 1], ["Siren", "Not siren"])
        ax.set_yticks([0, 1], ["Siren", "Not siren"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title("ML (INT8 CNN)" if det == "ml" else "DSP (hand-written)", fontsize=11)
    fig.suptitle(
        "Confusion matrices, live on the ESP32-S3, same 3-of-4 vote", fontsize=13, x=0.02, ha="left"
    )
    footnote(
        fig,
        "Counts are vote decisions. Actual siren: ambulance and police clips. "
        "Actual not siren: Indian traffic with horns and 11 songs at 1x and 2x. Shade and "
        "percentage are the share of each actual row.",
    )
    fig.tight_layout()
    return fig


def fig_scores(live: dict) -> plt.Figure:
    names = ["Recall", "Specificity", "Precision", "F1", "Balanced accuracy"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(len(names))
    for k, (det, color, label) in enumerate((("ml", ML, "ML"), ("dsp", DSP, "DSP"))):
        s = scores(live[det])
        bars = ax.bar(
            x + (k - 0.5) * 0.38,
            [s[n] for n in names],
            0.36,
            color=color,
            label=label,
            edgecolor="white",
            linewidth=1,
        )
        label_bars(ax, bars)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    recessive_grid(ax)
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.12))
    ax.set_title("Scores, live on the ESP32-S3, same 3-of-4 vote", loc="left", fontsize=13)
    footnote(
        fig,
        "Precision depends on how many sirens are in the test, so it is not a "
        "property of the detector alone. 28 siren vote decisions per detector; 151 (ML) and "
        "164 (DSP) non-siren.",
    )
    fig.tight_layout()
    return fig


def fig_music() -> plt.Figure:
    data = {d: music_counts(d) for d in ("ml", "dsp")}
    songs = sorted(
        {k[1] for d in data.values() for k in d},
        key=lambda s: -sum(v[0] for k, v in data["dsp"].items() if k[1] == s),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    for ax, speed in zip(axes, ("1x", "2x"), strict=True):
        y = np.arange(len(songs))[::-1]
        for k, (det, color, label) in enumerate((("ml", ML, "ML"), ("dsp", DSP, "DSP"))):
            rates = []
            for s in songs:
                key = next((k2 for k2 in data[det] if k2[1] == s and k2[2] == speed), None)
                f, n = data[det][key] if key else (0, 0)
                rates.append(f / n if n else 0.0)
            bars = ax.barh(y + (0.5 - k) * 0.38, rates, 0.36, color=color, label=label)
            for bar, song, rate in zip(bars, songs, rates, strict=True):
                bad = det == "dsp" and (MUSIC_EXCLUDED[1], speed) == (song, MUSIC_EXCLUDED[2])
                if bad:
                    bar.set_hatch("////")
                    bar.set_facecolor("white")
                    bar.set_edgecolor(DSP)
                text = f"{rate:.0%}" + ("  (song paused, not counted)" if bad else "")
                ax.annotate(
                    text,
                    (rate, bar.get_y() + bar.get_height() / 2),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                )
        ax.set_yticks(y, songs, fontsize=9)
        ax.set_xlim(0, 1.15)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_title(f"Played at {speed} speed", loc="left", fontsize=11)
        ax.set_xlabel("Votes that wrongly said siren (lower is better)")
        recessive_grid(ax, "x")
    axes[1].legend(loc="lower right")
    fig.suptitle(
        "False alarms on music, live on the ESP32-S3 (11 songs): lower is better",
        fontsize=13,
        x=0.02,
        ha="left",
    )
    footnote(
        fig,
        "Same speakers, volume, board position and 3-of-4 vote for both. In the "
        "DSP 1x run the Krishna flute theme paused after 7 s; that pair is left out of "
        "the totals. Protocol committed before recording: docs/music-test-protocol.md.",
    )
    fig.tight_layout()
    return fig


def fig_cost() -> plt.Figure:
    metrics = [
        ("Time per 1.04 s block", "ms", 330.2, 144.7),
        ("Flash, whole firmware", "KB", 622.1, 280.0),
        ("Static RAM, whole firmware", "KB", 283.7, 209.1),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, (title, unit, ml, dsp) in zip(axes, metrics, strict=True):
        bars = ax.bar(["ML", "DSP"], [ml, dsp], 0.55, color=[ML, DSP])
        label_bars(ax, bars, fmt="{:.0f} " + unit, scale=1)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, max(ml, dsp) * 1.18)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    fig.suptitle(
        "Cost on the ESP32-S3 at 160 MHz (lower is better)", fontsize=13, x=0.02, ha="left"
    )
    footnote(
        fig,
        "Time measured on the board over 100 blocks. ML also uses a 200 KB tensor "
        "arena in external PSRAM. Sizes from the PlatformIO build report.",
    )
    fig.tight_layout()
    return fig


# -------------------------------------------------------------------------- table


def score_table(live: dict) -> str:
    out = [
        "# Scores: ML vs DSP live on the ESP32-S3, same 3-of-4 vote",
        "",
        "Generated by `scripts/make_figures.py`. Counts are vote decisions.",
        "",
        "| | ML | DSP |",
        "|---|---|---|",
    ]
    for key, label in (
        ("tp", "True positives"),
        ("fn", "False negatives"),
        ("fp", "False positives"),
        ("tn", "True negatives"),
    ):
        out.append(f"| {label} | {live['ml'][key]} | {live['dsp'][key]} |")
    s_ml, s_dsp = scores(live["ml"]), scores(live["dsp"])
    for name in s_ml:
        out.append(f"| {name} | {s_ml[name]:.1%} | {s_dsp[name]:.1%} |")
    return "\n".join(out) + "\n"


def main() -> int:
    live = {d: live_confusion(d) for d in ("ml", "dsp")}
    OUT.mkdir(parents=True, exist_ok=True)
    figures = {
        "1_confusion_matrices": fig_confusion(live),
        "2_scores": fig_scores(live),
        "3_music_false_alarms_live": fig_music(),
        "4_device_cost": fig_cost(),
    }
    with PdfPages(OUT / "ml_vs_dsp_figures.pdf") as pdf:
        for name, fig in figures.items():
            fig.savefig(OUT / f"{name}.png", facecolor="white")
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)
    TABLE.write_text(score_table(live), encoding="utf-8")
    print(TABLE.read_text())
    print(f"{len(figures)} figures in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
