"""Report generation: tables, plots and the measured ML-vs-DSP write-up.

The report is generated *only* from benchmark artefacts: a results CSV
per detector/operating point (written by :mod:`withoutml.benchmark`) and
the manifest those CSVs came from.  Nothing here re-runs a detector, so
``docs/results.md`` is a pure function of ``results/raw`` — regenerate it
after re-running the benchmark and it will change only if the numbers did.
(The raw CSVs are gitignored as scratch; the committed tables and plots
are what pin the published numbers.)

Operating points
----------------
A 3 s clip is shorter than the ML detector's 4.16 s vote window, so the
system-vote path cannot fire on a lone clip by construction.  Reporting
one number for "ML" would therefore either flatter the DSP (system vote
scores 0 on clips) or flatter the ML (raw blocks ignore the firmware's
debounce).  The report keeps them apart:

``ml`` (``default``)
    INT8 CNN with the firmware's 4-window/3-vote consensus — the shipped
    behaviour, the only fair ML number for ``stream`` rows.
``ml-raw`` (``raw``)
    Per-block argmax without the vote — the only meaningful ML number
    for 3 s ``clip`` rows, and an upper bound on the system vote.
``dsp``
    Hand-written detector; its per-frame decision already is the shipped
    behaviour, so ``raw`` and ``default`` are the same file.

Public API
----------
``DetectorSummary``
    Aggregated metrics for one detector/operating point on one split.
``load_summary(...)``
    ``summarise()`` plus the raw rows and derived accessors.
``write_tables(...)``
    CSV tables under ``results/tables``.
``write_plots(...)``
    ``recall_vs_snr``, ``pr_curve`` and ``latency_cdf`` PNGs.
``render_markdown(...)``
    The ``docs/results.md`` body.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from withoutml.benchmark import _read_results, load_manifest, summarise
from withoutml.metrics import precision_recall_curve_points

__all__ = [
    "DetectorSummary",
    "DEFAULT_VARIANTS",
    "detect_provenance",
    "load_summary",
    "write_tables",
    "write_plots",
    "render_markdown",
]

#: (csv stem, display label) for the operating points the report compares.
DEFAULT_VARIANTS: tuple[tuple[str, str], ...] = (
    ("ml", "INT8 CNN (system vote)"),
    ("ml-raw", "INT8 CNN (raw block)"),
    ("dsp", "Hand-written DSP"),
)

def _duration_label(duration_s: float | None) -> str:
    """Format a stream length for prose, e.g. ``12`` or ``8``."""
    if duration_s is None:
        return ""
    if float(duration_s).is_integer():
        return str(int(duration_s))
    return f"{duration_s:g}"


def mode_labels(stream_duration_s: float | None = None) -> dict[str, str]:
    """Human labels per evaluation mode, with the measured stream length.

    The synthetic corpus streams are 12 s and the public corpus streams are
    8 s (real recordings are too short for 12 s streams once the upstream
    CNN's training files are excluded), so the prose must not hard-code a
    length that the manifest does not contain.
    """
    length = _duration_label(stream_duration_s)
    stream = f"{length} s stream" if length else "stream"
    return {
        "clip": "3 s clip",
        "stream": stream,
        "noise_stream": "noise-only stream",
    }


def _stream_duration(
    summaries: Sequence["DetectorSummary"],
    manifest_path: str | Path | None,
) -> float | None:
    """Stream length from the manifest, falling back to the result rows.

    The rows do not carry duration, so the manifest is the source of truth;
    when it is absent (unit-test fixtures) the caller gets ``None`` and the
    prose says "stream" without inventing a length.
    """
    if manifest_path is not None:
        path = Path(manifest_path)
        if path.is_file():
            durations = {
                float(rec["duration_s"])
                for rec in load_manifest(path)
                if rec.get("mode") in ("stream", "noise_stream")
                and rec.get("duration_s") is not None
            }
            if len(durations) == 1:
                return durations.pop()
    lengths = {
        float(r["duration_s"])
        for s in summaries
        for r in s.rows
        if r.get("mode") in ("stream", "noise_stream")
        and r.get("duration_s") not in (None, "")
    }
    return lengths.pop() if len(lengths) == 1 else None


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


@dataclass
class DetectorSummary:
    """One detector/operating point's metrics on one split, plus raw rows."""

    name: str
    split: str
    csv_path: Path
    metrics: dict
    operating_point: str = "default"
    label: str = ""
    rows: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.label:
            self.label = self.name

    @property
    def overall(self) -> dict:
        return self.metrics.get("overall") or {}

    def mode(self, mode: str) -> dict:
        return (self.metrics.get("by_mode") or {}).get(mode) or {}

    def mode_n(self, mode: str) -> int:
        return sum(1 for r in self.rows if r["mode"] == mode)

    def recall_at(self, snr: str) -> float | None:
        entry = (self.metrics.get("by_snr") or {}).get(snr)
        return None if entry is None else entry.get("recall")

    def score_series(self) -> tuple[np.ndarray, np.ndarray]:
        """(labels, scores) for detection rows, for precision-recall curves."""
        rows = [r for r in self.rows if r["mode"] in ("clip", "stream")]
        return (
            np.asarray([r["label"] for r in rows], dtype=int),
            np.asarray([r["score"] for r in rows], dtype=float),
        )

    def latencies(self) -> np.ndarray:
        return np.asarray(
            [
                float(r["latency_s"])
                for r in self.rows
                if r["mode"] == "stream" and r["latency_s"] not in (None, "")
            ],
            dtype=float,
        )


def load_summary(
    csv_path: str | Path,
    split: str,
    name: str,
    manifest_path: str | Path | None = None,
    *,
    operating_point: str | None = None,
    label: str | None = None,
) -> DetectorSummary:
    """Summarise one results CSV written by :func:`run_benchmark`."""
    csv_path = Path(csv_path)
    rows = _read_results(csv_path)
    if operating_point is None:
        operating_point = rows[0].get("operating_point", "default") if rows else "default"
    return DetectorSummary(
        name=name,
        split=split,
        csv_path=csv_path,
        metrics=summarise(csv_path, manifest_path),
        operating_point=str(operating_point),
        label=label or name,
        rows=rows,
    )


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _modes_present(summaries: Sequence[DetectorSummary]) -> list[str]:
    present = {r["mode"] for s in summaries for r in s.rows}
    return [m for m in ("clip", "stream") if m in present]


def quality_table(summaries: Sequence[DetectorSummary]) -> list[list[str]]:
    """Precision/recall/F1 per detector per evaluation mode."""
    modes = _modes_present(summaries)
    header = ["detector", "operating_point"]
    for mode in modes:
        header += [f"{mode}_n", f"{mode}_precision", f"{mode}_recall", f"{mode}_f1"]
    rows = [header]
    for summary in summaries:
        row = [summary.name, summary.operating_point]
        for mode in modes:
            entry = summary.mode(mode)
            row += [
                str(summary.mode_n(mode)),
                _fmt(entry.get("precision")),
                _fmt(entry.get("recall")),
                _fmt(entry.get("f1")),
            ]
        rows.append(row)
    return rows


def false_alarm_latency_table(summaries: Sequence[DetectorSummary]) -> list[list[str]]:
    """Noise false-alarm rate and stream latency per detector."""
    header = [
        "detector",
        "operating_point",
        "n_false_alarms",
        "noise_hours",
        "false_alarms_per_hour",
        "latency_n",
        "latency_mean_s",
        "latency_median_s",
        "latency_p95_s",
        "latency_max_s",
    ]
    rows = [header]
    for summary in summaries:
        latency = summary.metrics.get("latency") or {}
        rows.append(
            [
                summary.name,
                summary.operating_point,
                str(summary.metrics.get("n_false_alarms", 0)),
                _fmt(summary.metrics.get("noise_hours"), 4),
                _fmt(summary.metrics.get("false_alarms_per_hour"), 2),
                str(latency.get("n", 0)),
                _fmt(latency.get("mean")),
                _fmt(latency.get("median")),
                _fmt(latency.get("p95")),
                _fmt(latency.get("max")),
            ]
        )
    return rows


def snr_table(summaries: Sequence[DetectorSummary]) -> list[list[str]]:
    """Clip recall per SNR bucket (clips carry the SNR slices)."""
    snr_keys: list[str] = []
    for summary in summaries:
        for key in summary.metrics.get("by_snr") or {}:
            if key not in snr_keys:
                snr_keys.append(key)
    snr_keys.sort(key=lambda k: (k == "clean", float(k) if k != "clean" else 0.0))

    header = ["detector", "operating_point"] + [
        f"recall@{k}dB" if k != "clean" else "recall@clean" for k in snr_keys
    ]
    rows = [header]
    for summary in summaries:
        rows.append(
            [summary.name, summary.operating_point]
            + [_fmt(summary.recall_at(k)) for k in snr_keys]
        )
    return rows


def siren_type_table(summaries: Sequence[DetectorSummary]) -> list[list[str]]:
    """Recall per siren type, over positive rows only."""
    types: list[str] = []
    for summary in summaries:
        for key in summary.metrics.get("by_siren_type") or {}:
            if key not in types:
                types.append(key)
    header = ["detector", "operating_point"] + [f"recall@{t}" for t in types]
    rows = [header]
    for summary in summaries:
        entry = summary.metrics.get("by_siren_type") or {}
        rows.append(
            [summary.name, summary.operating_point]
            + [_fmt((entry.get(t) or {}).get("recall")) for t in types]
        )
    return rows


def mode_table(summaries: Sequence[DetectorSummary]) -> list[list[str]]:
    """Raw per-mode metrics, including the noise-only stream."""
    header = ["detector", "operating_point", "mode", "n", "precision", "recall", "f1"]
    rows = [header]
    for summary in summaries:
        for mode in ("clip", "stream", "noise_stream"):
            entry = summary.mode(mode)
            if not entry and summary.mode_n(mode) == 0:
                continue
            rows.append(
                [
                    summary.name,
                    summary.operating_point,
                    mode,
                    str(summary.mode_n(mode)),
                    _fmt(entry.get("precision")),
                    _fmt(entry.get("recall")),
                    _fmt(entry.get("f1")),
                ]
            )
    return rows


def _write_csv(path: Path, rows: list[list[str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(rows)
    return path


def write_tables(
    summaries: Iterable[DetectorSummary],
    out_dir: str | Path,
    prefix: str = "",
) -> dict[str, Path]:
    """Write the comparison tables; returns the paths written."""
    summaries = list(summaries)
    out_dir = Path(out_dir)
    stem = f"{prefix}_" if prefix else ""
    return {
        "quality": _write_csv(out_dir / f"{stem}quality.csv", quality_table(summaries)),
        "false_alarms_latency": _write_csv(
            out_dir / f"{stem}false_alarms_latency.csv",
            false_alarm_latency_table(summaries),
        ),
        "by_snr": _write_csv(out_dir / f"{stem}by_snr.csv", snr_table(summaries)),
        "by_mode": _write_csv(out_dir / f"{stem}by_mode.csv", mode_table(summaries)),
        "by_siren_type": _write_csv(
            out_dir / f"{stem}by_siren_type.csv", siren_type_table(summaries)
        ),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_recall_vs_snr(
    summaries: Iterable[DetectorSummary], out_path: str | Path
) -> Path:
    """Recall against clip SNR bucket, one line per detector/operating point."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(6.0, 3.6))

    for summary in summaries:
        by_snr = summary.metrics.get("by_snr") or {}
        points = [
            (float(k), v["recall"])
            for k, v in by_snr.items()
            if k != "clean" and v.get("recall") is not None
        ]
        points.sort()
        if not points:
            continue
        xs, ys = zip(*points)
        (line,) = ax.plot(xs, ys, marker="o", label=summary.label)
        clean = by_snr.get("clean")
        if clean and clean.get("recall") is not None:
            ax.axhline(
                clean["recall"],
                linestyle=":",
                linewidth=1.2,
                color=line.get_color(),
                label=f"{summary.label} (clean)",
            )

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Clip recall")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("Recall vs SNR (3 s clips)")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pr_curve(summaries: Iterable[DetectorSummary], out_path: str | Path) -> Path:
    """Precision-recall curve over each detector's continuous score."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(4.4, 3.6))

    for summary in summaries:
        labels, scores = summary.score_series()
        if labels.size == 0 or labels.min() == labels.max():
            continue
        precisions, recalls, _ = precision_recall_curve_points(labels, scores)
        ax.plot(recalls, precisions, label=summary.label)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("Precision-Recall (clips + streams)")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_latency_cdf(summaries: Iterable[DetectorSummary], out_path: str | Path) -> Path:
    """CDF of stream detection latency (onset -> first decision)."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))

    for summary in summaries:
        latencies = summary.latencies()
        if latencies.size == 0:
            continue
        ordered = np.sort(latencies)
        cdf = np.arange(1, ordered.size + 1) / float(ordered.size)
        ax.step(ordered, cdf, where="post", label=f"{summary.label} (n={ordered.size})")

    ax.set_xlabel("Latency (s)")
    ax.set_ylabel("CDF")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title("Stream detection latency")
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def write_plots(
    summaries: Iterable[DetectorSummary], out_dir: str | Path
) -> dict[str, Path]:
    summaries = list(summaries)
    out_dir = Path(out_dir)
    return {
        "recall_vs_snr": plot_recall_vs_snr(summaries, out_dir / "recall_vs_snr.png"),
        "pr_curve": plot_pr_curve(summaries, out_dir / "pr_curve.png"),
        "latency_cdf": plot_latency_cdf(summaries, out_dir / "latency_cdf.png"),
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _md_table(rows: list[list[str]]) -> str:
    header, *body = rows
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join("---" for _ in header) + "|")
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _delta(new: float | None, old: float | None) -> str:
    if new is None or old is None:
        return "n/a"
    return f"{new - old:+.3f}"


def _by_name(summaries: Sequence[DetectorSummary], name: str) -> DetectorSummary | None:
    return next((s for s in summaries if s.name == name), None)


def _public_corpus_note(
    manifest_path: str | Path | None,
    provenance: str,
    *,
    stream_s: float | None = None,
) -> list[str]:
    """State where public audio came from and that training files were excluded.

    ``corpus/README.md`` requires the leakage exclusion to be visible; a
    reader must be able to tell the CNN was not scored on the recordings
    its own training manifest lists.
    """
    if provenance not in ("public", "mixed") or manifest_path is None:
        return []
    path = Path(manifest_path)
    if not path.is_file():
        return []
    rows = [
        r
        for r in load_manifest(path)
        if "public" in (r.get("siren_type"), r.get("noise_type"))
    ]
    if not rows:
        return []
    siren_sources = {
        str(r.get("source_id") or r.get("item_id"))
        for r in rows
        if int(r.get("label", 0)) == 1
    }
    noise_sources = {
        str(r.get("source_id") or r.get("item_id"))
        for r in rows
        if int(r.get("label", 0)) == 0
    }
    length = _duration_label(stream_s)
    stream_text = (
        f"{length} s streams mix a real siren over a road-noise bed drawn from "
        "the same split; a siren shorter than the post-onset window is looped "
        "with a 10 ms crossfaded seam"
        if length
        else "streams mix a real siren over a road-noise bed from the same split"
    )
    return [
        f"- Public audio: {len(siren_sources)} siren + {len(noise_sources)} "
        "road-noise source recordings from the Sci Data 2022 release "
        "(16 kHz mono), split by source. Every recording whose filename "
        "appears in the upstream CNN's training manifest "
        "(`datasets/manifest.csv`, pinned commit) was excluded before "
        "splitting (`src/withoutml/leakage.py`), so neither path is scored "
        "on the other's training audio.",
        f"- Streams: {stream_text}.",
    ]


def _provenance_banner(provenance: str) -> list[str]:
    """Refuse to let synthetic numbers masquerade as benchmark evidence."""
    if provenance == "public":
        return []
    if provenance == "mixed":
        return [
            "> **Corpus is mixed.** The manifest combines synthetic fallback "
            "audio with public recordings, so recall by siren type mixes "
            "generated sweeps with real sirens.",
            "",
        ]
    return [
        "> **Pipeline smoke test — not benchmark evidence.** These numbers "
        "were produced on the **synthetic fallback corpus**, not the public "
        "dataset. `corpus/README.md` is explicit that synthetic results must "
        "never be reported as ML-vs-DSP findings: they exercise the whole "
        "pipeline and the tuner on generated wail/yelp/hi-lo sweeps and "
        "white/pink/brown noise, which are far easier than real emergency "
        "recordings. Treat the direction of each delta as a hint and the "
        "magnitudes as meaningless until the run is repeated on "
        "`10.6084/m9.figshare.19291472`.",
        "",
    ]


def render_markdown(
    summaries: Iterable[DetectorSummary],
    *,
    split: str,
    manifest_path: str | Path | None = None,
    plot_dir: str | Path = "results/plots",
    device_metrics: dict | None = None,
    provenance: str | None = None,
) -> str:
    """Render the results document body."""
    summaries = list(summaries)
    ml_system = _by_name(summaries, "ml")
    ml_raw = _by_name(summaries, "ml-raw")
    dsp = _by_name(summaries, "dsp")

    n_items = {s.name: s.metrics.get("n_items", 0) for s in summaries}

    manifest_label = (
        "synthetic fallback corpus" if manifest_path is None else str(manifest_path)
    )
    if provenance is None:
        provenance = (
            "synthetic"
            if manifest_path is None
            else detect_provenance(manifest_path)
        )

    lines: list[str] = [
        "# ML vs non-ML siren detection on ESP32-S3",
        "",
    ]
    stream_s = _stream_duration(summaries, manifest_path)
    labels = mode_labels(stream_s)

    lines += _provenance_banner(provenance)
    lines += [
        "Comparison of RescuePulse's INT8 CNN siren classifier and a "
        "hand-written DSP detector on the same 16 kHz capture pipeline and the "
        f"same audio, evaluated on the **{split}** split.",
        "",
        f"- Manifest: `{manifest_label}` (corpus: **{provenance}**)",
        "- Items scored: " + ", ".join(f"{k}={v}" for k, v in n_items.items()),
    ]
    lines += _public_corpus_note(manifest_path, provenance, stream_s=stream_s)
    lines += [
        "- DSP thresholds tuned on the dev split only, then frozen in "
        "`configs/dsp_params.json`; the test split is evaluated once.",
        "",
        "### Operating points",
        "",
        "A 3 s clip is shorter than the ML detector's 4.16 s vote window "
        "(`4 × 1.04 s`), so the ML *system* cannot fire on a lone clip by "
        "construction. ML is therefore reported twice and never as a single "
        "number:",
        "",
        "- **INT8 CNN (system vote)** — the shipped firmware path: 0.75 "
        "confidence gate plus 4-window/3-vote consensus. The only fair ML "
        "number for `stream` rows.",
        "- **INT8 CNN (raw block)** — per-block argmax without the vote. The "
        "only meaningful ML number for 3 s `clip` rows, and an upper bound "
        "for the system vote.",
        "- **Hand-written DSP** — its per-frame decision already is the "
        "shipped behaviour, so it has a single operating point.",
        "",
        "## Quality by evaluation mode",
        "",
        _md_table(quality_table(summaries)),
        "",
        f"`clip` = isolated 3 s recordings; `stream` = {labels['stream']}s "
        "with a siren onset at a randomised phase. Compare like with like: "
        "the `clip` columns are ML-raw vs DSP, the `stream` columns are "
        "ML-system vs DSP.",
        "",
        "## False alarms and latency",
        "",
        _md_table(false_alarm_latency_table(summaries)),
        "",
        "False alarms come from noise-only streams (`noise_stream` rows); "
        "latency is onset → first decision over `stream` rows and may be "
        "negative when a detector fires before the annotated onset.",
        "",
        "## Recall vs SNR",
        "",
        _md_table(snr_table(summaries)),
        "",
        f"![Recall vs SNR]({plot_dir}/recall_vs_snr.png)",
        "",
        "## Per-mode detail",
        "",
        _md_table(mode_table(summaries)),
        "",
        "`noise_stream` rows are scored only here and in the false-alarm "
        "rate: folding pure noise into precision/recall would mix \"did it "
        "fire on a siren\" with \"did it fire on nothing\".",
        "",
        "## Recall by siren type",
        "",
        _md_table(siren_type_table(summaries)),
        "",
        f"![Precision-Recall]({plot_dir}/pr_curve.png)",
        "",
        f"![Latency CDF]({plot_dir}/latency_cdf.png)",
        "",
    ]

    lines += _device_section(device_metrics)
    lines += _verdict(ml_system, ml_raw, dsp, stream_label=labels["stream"])
    lines += _reproduce()
    return "\n".join(lines)


def _device_section(device_metrics: dict | None) -> list[str]:
    lines = ["## On-device cost", ""]
    if device_metrics is None:
        lines += [
            "**PENDING — no ESP32-S3 attached.** `results/device_metrics.json` "
            "records the measurement as pending. Flash an env, capture the "
            "`RP_PERF` serial log and run `scripts/parse_device_metrics.py` "
            "(see `docs/hardware-measurement.md`). Until then the only "
            "on-device numbers available are the static build sizes:",
            "",
            "| env | flash used | RAM used |",
            "|---|---|---|",
            "| `edgehax_esp32s3_pro_ml` | 59.3 % (622 KB) | 86.6 % (284 KB) |",
            "| `edgehax_esp32s3_pro_dsp` | 26.6 % (279 KB) | 63.8 % (209 KB) |",
            "",
            "Both figures come from the `pio run` size report and are "
            "reproducible with `pio run -e <env> -d firmware`.",
            "",
        ]
        return lines
    lines += [_md_table(_device_table(device_metrics)), ""]
    return lines


def _device_table(device_metrics: dict) -> list[list[str]]:
    header = [
        "detector",
        "block mean (us)",
        "block p95 (us)",
        "block max (us)",
        "free heap (B)",
    ]
    rows = [header]
    for name in ("ml", "dsp"):
        blocks = device_metrics.get(f"blocks_{name}") or {}
        boot = device_metrics.get(f"boot_{name}") or {}
        if not blocks.get("count"):
            continue
        rows.append(
            [
                name,
                _fmt(blocks.get("mean_us"), 1),
                _fmt(blocks.get("p95_us"), 1),
                _fmt(blocks.get("max_us"), 1),
                _fmt(boot.get("free_heap"), 0),
            ]
        )
    if len(rows) == 1:
        rows.append(["n/a", "n/a", "n/a", "n/a", "n/a"])
    return rows


def _verdict(
    ml_system: DetectorSummary | None,
    ml_raw: DetectorSummary | None,
    dsp: DetectorSummary | None,
    *,
    stream_label: str = "stream",
) -> list[str]:
    """Bullet points that follow only from the measured numbers."""
    lines = ["## Where ML wins / where DSP wins", ""]
    evaluated = [s for s in (ml_system, ml_raw, dsp) if s is not None]
    if dsp is None or len(evaluated) == 1:
        return lines + ["- Only one detector was evaluated, so no comparison is made.", ""]

    bullets: list[str] = []

    # Clip quality: ML raw vs DSP.
    if ml_raw is not None:
        ml_c, dsp_c = ml_raw.mode("clip"), dsp.mode("clip")
        ml_f1, dsp_f1 = ml_c.get("f1"), dsp_c.get("f1")
        if ml_f1 is not None and dsp_f1 is not None:
            better = "DSP" if dsp_f1 > ml_f1 else "ML" if ml_f1 > dsp_f1 else "neither"
            if better == "neither":
                bullets.append(f"- 3 s clips: F1 is identical at {ml_f1:.3f}.")
            else:
                winner, loser = (dsp_f1, ml_f1) if better == "DSP" else (ml_f1, dsp_f1)
                bullets.append(
                    f"- 3 s clips (ML raw block vs DSP): {better} leads on F1, "
                    f"{winner:.3f} vs {loser:.3f}."
                )

    # Stream quality: ML system vs DSP.
    if ml_system is not None:
        ml_s, dsp_s = ml_system.mode("stream"), dsp.mode("stream")
        ml_f1, dsp_f1 = ml_s.get("f1"), dsp_s.get("f1")
        if ml_f1 is not None and dsp_f1 is not None:
            better = "DSP" if dsp_f1 > ml_f1 else "ML" if ml_f1 > dsp_f1 else "neither"
            if better == "neither":
                bullets.append(f"- {stream_label}s: F1 is identical at {ml_f1:.3f}.")
            else:
                winner, loser = (dsp_f1, ml_f1) if better == "DSP" else (ml_f1, dsp_f1)
                bullets.append(
                    f"- {stream_label}s (ML system vs DSP): {better} leads on F1, "
                    f"{winner:.3f} vs {loser:.3f}."
                )

    # Latency.
    latencies = [
        (s.name, (s.metrics.get("latency") or {}).get("mean"))
        for s in (ml_system, dsp)
        if s is not None
    ]
    latencies = [(n, v) for n, v in latencies if v is not None]
    if len(latencies) == 2:
        (n_fast, v_fast), (n_slow, v_slow) = sorted(latencies, key=lambda kv: kv[1])
        bullets.append(
            f"- Onset → detection is faster for {n_fast}: mean {v_fast:.3f} s vs "
            f"{v_slow:.3f} s ({n_slow}). The ML path cannot report before its "
            "4.16 s block plus vote window has filled."
        )

    # False alarms.
    fa = [
        (s.name, s.metrics.get("false_alarms_per_hour"))
        for s in (ml_system, dsp)
        if s is not None
    ]
    fa = [(n, v) for n, v in fa if v is not None]
    if len(fa) == 2:
        (n_quiet, v_quiet), (n_noisy, v_noisy) = sorted(fa, key=lambda kv: kv[1])
        if v_quiet == v_noisy:
            bullets.append(
                f"- Equal false-alarm rate on noise-only audio: {v_quiet:.2f}/h."
            )
        else:
            bullets.append(
                f"- {n_quiet} raises fewer false alarms on noise-only audio: "
                f"{v_quiet:.2f}/h vs {v_noisy:.2f}/h ({n_noisy})."
            )

    bullets.append(
        "- The DSP path needs no trained weights, no TFLite runtime and no "
        "MFCC front-end: one 512-point FFT plus a harmonic search per 10 ms "
        "frame, in a smaller binary and with a fraction of the RAM (see "
        "on-device cost above)."
    )
    bullets.append(
        "- The DSP thresholds were tuned on dev only and the test split was "
        "scored once; the ML constants are the upstream firmware values, "
        "never fitted here. Neither side was selected on the data it is "
        "reported on."
    )
    return lines + bullets + [""]


def _reproduce() -> list[str]:
    return [
        "## Reproduce",
        "",
        "```bash",
        "PYTHONPATH=src python scripts/verify_ml_parity.py",
        "# public corpus (Sci Data 2022, ~2.29 GB) — the leakage guard needs",
        "# datasets/manifest.csv from scripts/fetch_upstream_assets.py",
        "python corpus/fetch_public.py --dataset sci_data_2022 --extract",
        "python corpus/build_corpus.py --raw corpus/raw --out corpus/processed \\",
        "  --manifest corpus/manifests/benchmark_v1.jsonl \\",
        "  --include-public --public-only",
        "PYTHONPATH=src python scripts/tune_dsp.py \\",
        "  --manifest corpus/manifests/benchmark_v1.jsonl \\",
        "  --split dev --out configs/dsp_params.json",
        "PYTHONPATH=src python scripts/gen_dsp_params_header.py",
        "PYTHONPATH=src python scripts/run_benchmark.py \\",
        "  --manifest corpus/manifests/benchmark_v1.jsonl \\",
        "  --split test --detector both --out results/raw",
        "PYTHONPATH=src python scripts/run_benchmark.py \\",
        "  --manifest corpus/manifests/benchmark_v1.jsonl \\",
        "  --split test --detector ml --operating-point raw \\",
        "  --out results/raw",
        "PYTHONPATH=src python scripts/make_report.py \\",
        "  --manifest corpus/manifests/benchmark_v1.jsonl --split test",
        "```",
        "",
    ]


def load_device_metrics(path: str | Path) -> dict | None:
    """Read ``results/device_metrics.json`` when it holds real measurements."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if str(data.get("status", "")).lower() != "ok":
        return None
    return data


def manifest_item_count(manifest_path: str | Path, split: str) -> int:
    """Number of manifest rows for ``split`` (used for report sanity checks)."""
    return sum(1 for r in load_manifest(manifest_path) if r.get("split") == split)


def detect_provenance(manifest_path: str | Path) -> str:
    """Classify a manifest as ``synthetic``, ``public`` or ``mixed``.

    ``corpus/README.md`` forbids reporting synthetic-corpus numbers as
    ML-vs-DSP evidence, so the report must know which corpus it scored.
    Synthetic rows are generated by ``build_synthetic_corpus`` with
    ``synth_`` item ids; public rows carry ``siren_type == "public"`` or
    ``noise_type == "public"``.
    """
    synthetic = public = 0
    for record in load_manifest(manifest_path):
        tags = {str(record.get("siren_type") or ""), str(record.get("noise_type") or "")}
        if "public" in tags:
            public += 1
        else:
            synthetic += 1
    if public and synthetic:
        return "mixed"
    if public:
        return "public"
    return "synthetic"
