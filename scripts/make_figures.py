#!/usr/bin/env python3
"""Figures and score tables for the ML vs DSP comparison (v2 results).

Reads the held-out PC results (``results/raw/holdout_v2.csv``), the live board
logs (``results/live/``) and the measured device cost, and writes PNG figures,
one PDF with all of them, and ``results/tables/scores_v2.md``.

Usage:
    PYTHONPATH=src python scripts/make_figures.py
"""

from __future__ import annotations

import csv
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

from withoutml.holdout import grouped_ci  # noqa: E402

HOLDOUT = REPO / "results" / "raw" / "holdout_v2.csv"
LIVE = REPO / "results" / "live"
OUT = REPO / "results" / "plots" / "v2"
TABLE = REPO / "results" / "tables" / "scores_v2.md"

ML, DSP = "#257de0", "#f47230"  # validated categorical slots 1 and 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
LEVEL = "0.1"
DEADLINE_S = 10.0
# Left out of the paired music totals: this song paused after 7 s in the DSP run.
MUSIC_EXCLUDED = ("indian classical flute", "Krishna theme flute", "1x")

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "figure.dpi": 100,
    "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


# --------------------------------------------------------------------------- data

def holdout_rows() -> list[dict]:
    with open(HOLDOUT, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def detected(row: dict, limit: float = DEADLINE_S) -> bool:
    return row["delay_s"] != "" and float(row["delay_s"]) <= limit


def fired(row: dict) -> bool:
    return row["false_alarm"] == "True"


def pc_confusion(rows: list[dict], detector: str, level: str = LEVEL) -> dict:
    sel = [r for r in rows if r["detector"] == detector and r["level"] == level]
    pos = [r for r in sel if r["category"] == "siren"]
    neg = [r for r in sel if r["category"] != "siren"]
    tp = sum(detected(r) for r in pos)
    fp = sum(fired(r) for r in neg)
    return {"tp": tp, "fn": len(pos) - tp, "fp": fp, "tn": len(neg) - fp, "pos": pos, "neg": neg}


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
        f"fair_{detector}_police.txt")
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
    return {"Recall": recall, "Specificity": spec, "Precision": precision, "F1": f1,
            "Balanced accuracy": (recall + spec) / 2,
            "False-alarm rate": fp / (tn + fp)}


# ------------------------------------------------------------------------ helpers

def label_bars(ax, bars, fmt="{:.0f}%", scale=100.0, horizontal=False) -> None:
    for bar in bars:
        value = bar.get_width() if horizontal else bar.get_height()
        text = fmt.format(value * scale if scale != 1 else value)
        if horizontal:
            ax.annotate(text, (value, bar.get_y() + bar.get_height() / 2), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
        else:
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8,
                        color=INK)


def recessive_grid(ax, axis="y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def footnote(fig, text: str) -> None:
    fig.text(0.01, -0.02, text, fontsize=8, color=INK2, ha="left", va="top", wrap=True)


# ------------------------------------------------------------------------ figures

def fig_confusion(pc: dict, live: dict) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.6))
    setups = [("PC held-out test: 20.8 s streams", pc, "streams"),
              ("Live on the ESP32-S3: vote decisions", live, "decisions")]
    for row, (title, data, _unit) in enumerate(setups):
        for col, det in enumerate(("ml", "dsp")):
            c = data[det]
            m = np.array([[c["tp"], c["fn"]], [c["fp"], c["tn"]]], dtype=float)
            share = m / m.sum(axis=1, keepdims=True)
            ax = axes[row, col]
            ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    dark = share[i, j] > 0.55
                    ax.text(j, i, f"{int(m[i, j])}\n{100 * share[i, j]:.0f}%", ha="center",
                            va="center", fontsize=12, color="white" if dark else INK)
            ax.set_xticks([0, 1], ["Siren", "Not siren"])
            ax.set_yticks([0, 1], ["Siren", "Not siren"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            for side in ax.spines.values():
                side.set_visible(False)
            ax.tick_params(length=0)
            name = "ML (INT8 CNN)" if det == "ml" else "DSP (hand-written)"
            ax.set_title(f"{name}\n{title}", fontsize=10, color=INK)
    fig.suptitle("Confusion matrices, both detectors with the same 3-of-4 vote",
                 fontsize=13, x=0.02, ha="left")
    footnote(fig, "PC: 240 siren streams (siren counts as found within 10 s of onset) and 274 "
             "non-siren streams at 0.1 RMS. Live: decisions while sirens played (ambulance, "
             "police) and while Indian traffic or 11 songs played. Shade and percentage are the "
             "share of each actual row.")
    fig.tight_layout()
    return fig


def fig_scores(pc: dict, live: dict) -> plt.Figure:
    names = ["Recall", "Specificity", "Precision", "F1", "Balanced accuracy"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (title, data) in zip(axes, (("PC held-out test", pc), ("Live on the board", live)),
                                 strict=True):
        x = np.arange(len(names))
        for k, (det, color, label) in enumerate(((("ml", ML, "ML")), ("dsp", DSP, "DSP"))):
            s = scores(data[det])
            bars = ax.bar(x + (k - 0.5) * 0.38, [s[n] for n in names], 0.36, color=color,
                          label=label, edgecolor="white", linewidth=1)
            label_bars(ax, bars)
        ax.set_xticks(x, names, rotation=0, fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_title(title, loc="left", fontsize=11)
        recessive_grid(ax)
    axes[1].legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.16))
    fig.suptitle("Scores, same 3-of-4 vote", fontsize=13, x=0.02, ha="left")
    footnote(fig, "Precision depends on how many sirens are in the test set, so it is not a "
             "property of the detector alone. Live figures come from a few clips; the PC test "
             "is the larger sample.")
    fig.tight_layout()
    return fig


def fig_detection_time(rows: list[dict]) -> plt.Figure:
    t = np.linspace(0, 16, 161)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    series = [("ml", ML, "-", "ML, vote"), ("dsp-vote", DSP, "-", "DSP, vote"),
              ("ml-raw", ML, "--", "ML, no vote"), ("dsp", DSP, "--", "DSP, no vote")]
    for det, color, style, label in series:
        sirens = [r for r in rows if r["detector"] == det and r["level"] == LEVEL
                  and r["category"] == "siren"]
        delays = np.array([float(r["delay_s"]) if r["delay_s"] else np.inf for r in sirens])
        curve = [(delays <= x).mean() for x in t]
        ax.plot(t, curve, style, color=color, linewidth=2, label=label)
        ax.annotate(f"{label} {curve[-1]:.0%}", (t[-1], curve[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Seconds after the siren starts")
    ax.set_ylabel("Siren streams detected")
    recessive_grid(ax, "both")
    ax.set_title("How fast each detector finds a siren (PC held-out, 240 streams)",
                 loc="left", fontsize=12)
    footnote(fig, "Solid: with the 3-of-4 vote. Dashed: every 1.04 s block decides alone. "
             "The vote needs 3 siren blocks, so it cannot fire in under about 2.5 s.")
    fig.tight_layout()
    return fig


def fig_false_alarms(rows: list[dict]) -> plt.Figure:
    cats = ["horn", "hornbase", "traffic", "engine", "speech", "music", "church_bell",
            "bird", "dog", "rain"]
    nice = {"horn": "Car horns", "hornbase": "HornBase horn streams", "traffic": "Traffic",
            "engine": "Engines", "speech": "Speech", "music": "Music", "church_bell":
            "Church bells", "bird": "Birds", "dog": "Dogs", "rain": "Rain"}
    fig, ax = plt.subplots(figsize=(8, 5.6))
    y = np.arange(len(cats))[::-1]
    for k, (det, color, label) in enumerate((("ml", ML, "ML"), ("dsp-vote", DSP, "DSP"))):
        rates, lo, hi = [], [], []
        for c in cats:
            sel = [r for r in rows if r["detector"] == det and r["level"] == LEVEL
                   and r["category"] == c]
            v = np.array([fired(r) for r in sel], dtype=float)
            a, b = grouped_ci(v, np.array([r["group"] for r in sel]))
            rates.append(v.mean())
            lo.append(v.mean() - a)
            hi.append(b - v.mean())
        bars = ax.barh(y + (0.5 - k) * 0.38, rates, 0.36, color=color, label=label,
                       xerr=[lo, hi], error_kw={"ecolor": INK2, "elinewidth": 0.8,
                                                "capsize": 2})
        for bar, rate, up in zip(bars, rates, hi, strict=True):
            ax.annotate(f"{rate:.0%}", (rate + up, bar.get_y() + bar.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)
    counts = {c: sum(1 for r in rows if r["detector"] == "ml" and r["level"] == LEVEL
                     and r["category"] == c) for c in cats}
    ax.set_yticks(y, [f"{nice[c]} (n={counts[c]})" for c in cats])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("Streams with at least one false alarm")
    recessive_grid(ax, "x")
    ax.legend(loc="lower right")
    ax.set_title("False alarms by sound type (PC held-out, same vote)", loc="left", fontsize=12)
    footnote(fig, "Error bars: 95% intervals from resampling whole source recordings. "
             "Classes with n=10 are small; read their intervals, not just the bars.")
    fig.tight_layout()
    return fig


def fig_music() -> plt.Figure:
    data = {d: music_counts(d) for d in ("ml", "dsp")}
    songs = sorted({k[1] for d in data.values() for k in d},
                   key=lambda s: -sum(v[0] for k, v in data["dsp"].items() if k[1] == s))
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
                ax.annotate(text, (rate, bar.get_y() + bar.get_height() / 2), xytext=(3, 0),
                            textcoords="offset points", va="center", fontsize=8)
        ax.set_yticks(y, songs, fontsize=9)
        ax.set_xlim(0, 1.15)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_title(f"Played at {speed} speed", loc="left", fontsize=11)
        ax.set_xlabel("Vote decisions that said siren")
        recessive_grid(ax, "x")
    axes[1].legend(loc="lower right")
    fig.suptitle("Music mistaken for a siren, live on the ESP32-S3 (11 songs)", fontsize=13,
                 x=0.02, ha="left")
    footnote(fig, "Same speakers, volume, board position and 3-of-4 vote for both. In the "
             "DSP 1x run the Krishna flute theme paused after 7 s; that pair is left out of "
             "the totals. Protocol committed before recording: docs/music-test-protocol.md.")
    fig.tight_layout()
    return fig


def fig_cost() -> plt.Figure:
    metrics = [("Time per 1.04 s block", "ms", 330.2, 144.7),
               ("Flash, whole firmware", "KB", 622.1, 280.0),
               ("Static RAM, whole firmware", "KB", 283.7, 209.1)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, (title, unit, ml, dsp) in zip(axes, metrics, strict=True):
        bars = ax.bar(["ML", "DSP"], [ml, dsp], 0.55, color=[ML, DSP])
        label_bars(ax, bars, fmt="{:.0f} " + unit, scale=1)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, max(ml, dsp) * 1.18)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    fig.suptitle("Cost on the ESP32-S3 at 160 MHz (lower is better)", fontsize=13, x=0.02,
                 ha="left")
    footnote(fig, "Time measured on the board over 100 blocks. ML also uses a 200 KB tensor "
             "arena in external PSRAM. Sizes from the PlatformIO build report.")
    fig.tight_layout()
    return fig


def fig_snr(rows: list[dict]) -> plt.Figure:
    snrs = ["20.0", "10.0", "0.0"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(snrs))
    for k, (det, color, label) in enumerate((("ml", ML, "ML"), ("dsp-vote", DSP, "DSP"))):
        vals = []
        for s in snrs:
            sel = [r for r in rows if r["detector"] == det and r["level"] == LEVEL
                   and r["category"] == "siren" and r["snr_db"] == s]
            vals.append(np.mean([detected(r) for r in sel]))
        bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=color, label=label)
        label_bars(ax, bars)
    ax.set_xticks(x, ["20 dB", "10 dB", "0 dB (siren as loud as traffic)"])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("Sirens found within 10 s")
    recessive_grid(ax)
    ax.legend(loc="upper right")
    ax.set_title("Siren detection as traffic gets louder (PC, same vote, 80 per bar)",
                 loc="left", fontsize=12)
    fig.tight_layout()
    return fig


# -------------------------------------------------------------------------- table

def score_table(rows: list[dict], pc: dict, live: dict) -> str:
    out = ["# Scores v2: ML vs DSP with the same 3-of-4 vote", "",
           "Generated by `scripts/make_figures.py`.", ""]
    for title, data, unit in (("PC held-out test (0.1 RMS)", pc, "streams"),
                              ("Live on the ESP32-S3", live, "vote decisions")):
        out += [f"## {title}", "", f"Counts are {unit}.", "",
                "| | ML | DSP |", "|---|---|---|"]
        for key, label in (("tp", "True positives"), ("fn", "False negatives"),
                           ("fp", "False positives"), ("tn", "True negatives")):
            out.append(f"| {label} | {data['ml'][key]} | {data['dsp'][key]} |")
        s_ml, s_dsp = scores(data["ml"]), scores(data["dsp"])
        for name in s_ml:
            out.append(f"| {name} | {s_ml[name]:.1%} | {s_dsp[name]:.1%} |")
        out.append("")
    out += ["## PC: 95% intervals (resampling source recordings)", "",
            "| | ML | DSP |", "|---|---|---|"]
    for label, test, cat in (("Recall within 10 s", detected, lambda c: c == "siren"),
                             ("False-alarm rate", fired, lambda c: c != "siren")):
        cells = []
        for det in ("ml", "dsp-vote"):
            sel = [r for r in rows if r["detector"] == det and r["level"] == LEVEL
                   and cat(r["category"])]
            v = np.array([test(r) for r in sel], dtype=float)
            a, b = grouped_ci(v, np.array([r["group"] for r in sel]))
            cells.append(f"{v.mean():.1%} ({a:.1%} to {b:.1%})")
        out.append(f"| {label} | {cells[0]} | {cells[1]} |")
    return "\n".join(out) + "\n"


def main() -> int:
    rows = holdout_rows()
    pc = {"ml": pc_confusion(rows, "ml"), "dsp": pc_confusion(rows, "dsp-vote")}
    live = {d: live_confusion(d) for d in ("ml", "dsp")}
    OUT.mkdir(parents=True, exist_ok=True)
    figures = {
        "1_confusion_matrices": fig_confusion(pc, live),
        "2_scores": fig_scores(pc, live),
        "3_music_false_alarms_live": fig_music(),
        "4_false_alarms_by_sound": fig_false_alarms(rows),
        "5_detection_speed": fig_detection_time(rows),
        "6_detection_vs_noise": fig_snr(rows),
        "7_device_cost": fig_cost(),
    }
    with PdfPages(OUT / "ml_vs_dsp_figures.pdf") as pdf:
        for name, fig in figures.items():
            fig.savefig(OUT / f"{name}.png", facecolor="white")
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)
    TABLE.write_text(score_table(rows, pc, live), encoding="utf-8")
    print(TABLE.read_text())
    print(f"{len(figures)} figures in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
