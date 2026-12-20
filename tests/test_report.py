"""Tests for the report generator (Task 8).

Fixtures are hand-written results CSVs, so no detector, TensorFlow or
tuned parameters are needed: the report must be reproducible from the
committed artefacts alone.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from withoutml.benchmark import CSV_COLUMNS
from withoutml.report import (
    DetectorSummary,
    detect_provenance,
    load_device_metrics,
    load_summary,
    render_markdown,
    write_plots,
    write_tables,
)

ROOT = Path(__file__).resolve().parent.parent


def _row(
    item_id: str,
    detector: str,
    mode: str,
    label: int,
    pred: int,
    score: float,
    detected: bool,
    *,
    latency_s: float | None = None,
    snr_db: float | None = None,
    siren_type: str | None = None,
    noise_type: str | None = None,
    operating_point: str = "default",
) -> dict:
    return {
        "item_id": item_id,
        "detector": detector,
        "split": "test",
        "mode": mode,
        "label": label,
        "pred": pred,
        "score": score,
        "detected": str(detected),
        "latency_s": "" if latency_s is None else str(latency_s),
        "snr_db": "" if snr_db is None else str(snr_db),
        "siren_type": "" if siren_type is None else siren_type,
        "noise_type": "" if noise_type is None else noise_type,
        "operating_point": operating_point,
    }


def _write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


#: (item_id, mode, label, duration_s, snr_db, siren_type, noise_type)
ITEMS = [
    ("item_0", "clip", 1, 3.0, 10.0, "wail", None),
    ("item_1", "clip", 1, 3.0, 0.0, "wail", None),
    ("item_2", "clip", 0, 3.0, None, None, "white"),
    ("item_3", "stream", 1, 12.0, 10.0, "wail", None),
    ("item_4", "stream", 1, 12.0, 10.0, "yelp", None),
    ("item_5", "noise_stream", 0, 12.0, None, None, "white"),
]


def _manifest(tmp_path: Path) -> Path:
    rows = [
        {
            "item_id": item_id,
            "label": label,
            "split": "test",
            "mode": mode,
            "duration_s": duration,
            "snr_db": snr_db,
            "siren_type": siren_type,
            "noise_type": noise_type,
        }
        for item_id, mode, label, duration, snr_db, siren_type, noise_type in ITEMS
    ]
    path = tmp_path / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _ml_system_rows() -> list[dict]:
    """System vote: cannot fire on a 3 s clip, fires late on streams."""
    return [
        _row("item_0", "ml", "clip", 1, 0, 0.95, False, snr_db=10.0, siren_type="wail"),
        _row("item_1", "ml", "clip", 1, 0, 0.90, False, snr_db=0.0, siren_type="wail"),
        _row("item_2", "ml", "clip", 0, 0, 0.10, False, noise_type="white"),
        _row("item_3", "ml", "stream", 1, 1, 0.96, True, latency_s=3.64, snr_db=10.0, siren_type="wail"),
        _row("item_4", "ml", "stream", 1, 1, 0.97, True, latency_s=3.90, snr_db=10.0, siren_type="yelp"),
        _row("item_5", "ml", "noise_stream", 0, 0, 0.05, False, noise_type="white"),
    ]


def _ml_raw_rows() -> list[dict]:
    """Raw per-block: fires on clips, faster on streams, no vote."""
    return [
        _row("item_0", "ml", "clip", 1, 1, 0.95, True, snr_db=10.0, siren_type="wail", operating_point="raw"),
        _row("item_1", "ml", "clip", 1, 1, 0.90, True, snr_db=0.0, siren_type="wail", operating_point="raw"),
        _row("item_2", "ml", "clip", 0, 0, 0.10, False, noise_type="white", operating_point="raw"),
        _row("item_3", "ml", "stream", 1, 1, 0.96, True, latency_s=1.30, snr_db=10.0, siren_type="wail", operating_point="raw"),
        _row("item_4", "ml", "stream", 1, 1, 0.97, True, latency_s=1.56, snr_db=10.0, siren_type="yelp", operating_point="raw"),
        _row("item_5", "ml", "noise_stream", 0, 0, 0.05, False, noise_type="white", operating_point="raw"),
    ]


def _dsp_rows() -> list[dict]:
    return [
        _row("item_0", "dsp", "clip", 1, 1, 0.88, True, snr_db=10.0, siren_type="wail"),
        _row("item_1", "dsp", "clip", 1, 1, 0.80, True, snr_db=0.0, siren_type="wail"),
        _row("item_2", "dsp", "clip", 0, 0, 0.20, False, noise_type="white"),
        _row("item_3", "dsp", "stream", 1, 1, 0.85, True, latency_s=0.20, snr_db=10.0, siren_type="wail"),
        _row("item_4", "dsp", "stream", 1, 1, 0.90, True, latency_s=0.30, snr_db=10.0, siren_type="yelp"),
        _row("item_5", "dsp", "noise_stream", 0, 1, 0.70, True, noise_type="white"),
    ]


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Write the three result CSVs; returns (manifest, raw dir)."""
    manifest = _manifest(tmp_path)
    raw = tmp_path / "raw"
    _write_csv(raw / "ml_test_default.csv", _ml_system_rows())
    _write_csv(raw / "ml_test_raw.csv", _ml_raw_rows())
    _write_csv(raw / "dsp_test_default.csv", _dsp_rows())
    return manifest, raw


def _summaries(tmp_path: Path) -> list[DetectorSummary]:
    manifest, raw = _fixture(tmp_path)
    return [
        load_summary(raw / "ml_test_default.csv", "test", "ml", manifest,
                     operating_point="default", label="INT8 CNN (system vote)"),
        load_summary(raw / "ml_test_raw.csv", "test", "ml-raw", manifest,
                     operating_point="raw", label="INT8 CNN (raw block)"),
        load_summary(raw / "dsp_test_default.csv", "test", "dsp", manifest,
                     operating_point="default", label="Hand-written DSP"),
    ]


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def test_summary_reads_operating_point_and_label(tmp_path: Path) -> None:
    ml, ml_raw, dsp = _summaries(tmp_path)

    assert ml.operating_point == "default"
    assert ml_raw.operating_point == "raw"
    assert dsp.label == "Hand-written DSP"
    assert ml.metrics["n_items"] == 6


def test_mode_metrics_and_counts(tmp_path: Path) -> None:
    ml, ml_raw, dsp = _summaries(tmp_path)

    # The system vote cannot fire on a 3 s clip.
    assert ml.mode("clip")["recall"] == 0.0
    assert ml.mode("clip")["f1"] == 0.0
    assert ml_raw.mode("clip")["recall"] == 1.0
    assert ml_raw.mode("clip")["f1"] == 1.0
    # DSP fires on both siren clips and stays quiet on the noise clip.
    assert dsp.mode("clip")["precision"] == 1.0

    assert ml.mode_n("clip") == 3
    assert ml.mode_n("stream") == 2
    assert ml.mode_n("noise_stream") == 1


def test_false_alarms_and_latency(tmp_path: Path) -> None:
    ml, ml_raw, dsp = _summaries(tmp_path)

    assert ml.metrics["n_false_alarms"] == 0
    assert ml.metrics["false_alarms_per_hour"] == 0.0
    assert dsp.metrics["n_false_alarms"] == 1
    assert dsp.metrics["false_alarms_per_hour"] == pytest.approx(300.0)

    assert ml.latencies().tolist() == [3.64, 3.90]
    assert ml_raw.latencies().tolist() == [1.30, 1.56]
    assert dsp.latencies().tolist() == [0.20, 0.30]
    assert ml.metrics["latency"]["mean"] == pytest.approx(3.77)


def test_siren_type_recall_ignores_negative_rows(tmp_path: Path) -> None:
    """Noise clips have no siren type; they must not create an 'unknown' bucket."""
    ml, ml_raw, dsp = _summaries(tmp_path)

    assert set(dsp.metrics["by_siren_type"]) == {"wail", "yelp"}
    assert dsp.metrics["by_siren_type"]["wail"]["recall"] == 1.0
    assert "unknown" not in ml_raw.metrics["by_siren_type"]


def test_score_series_excludes_noise_stream(tmp_path: Path) -> None:
    ml, _, _ = _summaries(tmp_path)
    labels, scores = ml.score_series()
    assert labels.tolist() == [1, 1, 0, 1, 1]
    assert scores.shape == labels.shape


# ---------------------------------------------------------------------------
# Tables and plots
# ---------------------------------------------------------------------------


def test_write_tables(tmp_path: Path) -> None:
    summaries = _summaries(tmp_path)
    paths = write_tables(summaries, tmp_path / "tables")

    assert set(paths) == {
        "quality",
        "false_alarms_latency",
        "by_snr",
        "by_mode",
        "by_siren_type",
    }
    for path in paths.values():
        assert path.is_file() and path.stat().st_size > 0

    quality = paths["quality"].read_text().splitlines()
    assert quality[0].startswith("detector,operating_point,clip_n")
    assert len(quality) == 4  # header + 3 operating points
    assert "ml-raw,raw" in paths["quality"].read_text()

    fa = paths["false_alarms_latency"].read_text()
    assert "false_alarms_per_hour" in fa
    assert "latency_p95_s" in fa

    by_snr = paths["by_snr"].read_text()
    assert "recall@10dB" in by_snr and "recall@clean" in by_snr

    by_mode = paths["by_mode"].read_text()
    assert "noise_stream" in by_mode and "stream" in by_mode

    by_type = paths["by_siren_type"].read_text()
    assert "recall@wail" in by_type and "recall@yelp" in by_type
    assert "unknown" not in by_type


def test_write_tables_prefix(tmp_path: Path) -> None:
    summaries = _summaries(tmp_path)
    paths = write_tables(summaries, tmp_path / "tables", prefix="test")
    assert all(p.name.startswith("test_") for p in paths.values())


def test_write_plots(tmp_path: Path) -> None:
    summaries = _summaries(tmp_path)
    paths = write_plots(summaries, tmp_path / "plots")

    assert set(paths) == {"recall_vs_snr", "pr_curve", "latency_cdf"}
    for path in paths.values():
        assert path.is_file()
        assert path.stat().st_size > 1000
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def test_render_markdown_structure(tmp_path: Path) -> None:
    summaries = _summaries(tmp_path)
    markdown = render_markdown(
        summaries,
        split="test",
        manifest_path=tmp_path / "manifest.jsonl",
        plot_dir="results/plots",
    )

    for heading in (
        "# ML vs non-ML siren detection on ESP32-S3",
        "### Operating points",
        "## Quality by evaluation mode",
        "## False alarms and latency",
        "## Recall vs SNR",
        "## Per-mode detail",
        "## Recall by siren type",
        "## On-device cost",
        "## Where ML wins / where DSP wins",
        "## Reproduce",
    ):
        assert heading in markdown, f"missing heading {heading!r}"

    assert "![Recall vs SNR](results/plots/recall_vs_snr.png)" in markdown
    assert "![Precision-Recall](results/plots/pr_curve.png)" in markdown
    assert "![Latency CDF](results/plots/latency_cdf.png)" in markdown
    assert "PENDING" in markdown
    assert "| ml | default |" in markdown
    assert "| ml-raw | raw |" in markdown
    assert "| dsp | default |" in markdown


def test_render_markdown_explains_the_vote_window(tmp_path: Path) -> None:
    """The report must say why ML is shown twice, or the numbers look broken."""
    markdown = render_markdown(_summaries(tmp_path), split="test")
    assert "4.16 s vote window" in markdown
    assert "raw block" in markdown.lower()
    assert "system vote" in markdown.lower()


def test_render_markdown_verdict_follows_the_numbers(tmp_path: Path) -> None:
    manifest, raw = _fixture(tmp_path)
    summaries = [
        load_summary(raw / "ml_test_default.csv", "test", "ml", manifest,
                     operating_point="default", label="INT8 CNN (system vote)"),
        load_summary(raw / "ml_test_raw.csv", "test", "ml-raw", manifest,
                     operating_point="raw", label="INT8 CNN (raw block)"),
        load_summary(raw / "dsp_test_default.csv", "test", "dsp", manifest,
                     operating_point="default", label="Hand-written DSP"),
    ]
    markdown = render_markdown(summaries, split="test", manifest_path=manifest)
    verdict = markdown.split("## Where ML wins / where DSP wins")[1]

    # Fixture: DSP leads both clip (0.667 vs 1.0 precision aside) and stream F1,
    # detects faster, and has the false alarms.
    assert "3 s clips" in verdict
    assert "12 s streams" in verdict
    assert "faster for dsp" in verdict
    assert "ml raises fewer false alarms" in verdict


def test_render_markdown_with_device_metrics(tmp_path: Path) -> None:
    device = {
        "status": "ok",
        "blocks_ml": {"count": 200, "mean_us": 90000.0, "p95_us": 95000.0, "max_us": 99000.0},
        "blocks_dsp": {"count": 1200, "mean_us": 1500.0, "p95_us": 1800.0, "max_us": 2200.0},
        "boot_ml": {"free_heap": 180000},
        "boot_dsp": {"free_heap": 250000},
    }
    markdown = render_markdown(
        _summaries(tmp_path), split="test", device_metrics=device
    )
    section = markdown.split("## On-device cost")[1].split("## Where ML wins")[0]
    assert "PENDING" not in section
    assert "90000.0" in section and "1500.0" in section
    assert "180000" in section


def test_render_markdown_device_metrics_without_samples(tmp_path: Path) -> None:
    """A parsed log with no block records must not print a fake row."""
    markdown = render_markdown(
        _summaries(tmp_path), split="test", device_metrics={"status": "ok"}
    )
    section = markdown.split("## On-device cost")[1].split("## Where ML wins")[0]
    assert "| n/a |" in section


def test_single_detector_report(tmp_path: Path) -> None:
    manifest, raw = _fixture(tmp_path)
    summaries = [load_summary(raw / "dsp_test_default.csv", "test", "dsp", manifest)]
    markdown = render_markdown(summaries, split="test", manifest_path=manifest)
    assert "Only one detector was evaluated" in markdown


def test_report_without_ml_raw_still_renders(tmp_path: Path) -> None:
    """Missing raw ML must degrade to the system-vote-only comparison."""
    manifest, raw = _fixture(tmp_path)
    summaries = [
        load_summary(raw / "ml_test_default.csv", "test", "ml", manifest),
        load_summary(raw / "dsp_test_default.csv", "test", "dsp", manifest),
    ]
    markdown = render_markdown(summaries, split="test", manifest_path=manifest)
    assert "3 s clips (ML raw block vs DSP)" not in markdown
    assert "12 s streams" in markdown


def test_render_markdown_stream_length_follows_the_manifest(tmp_path: Path) -> None:
    """Public corpus streams are 8 s; prose must not hard-code 12 s."""
    summaries = _summaries(tmp_path)
    manifest = tmp_path / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    for row in rows:
        if row["mode"] in ("stream", "noise_stream"):
            row["duration_s"] = 8.0
    manifest.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    markdown = render_markdown(summaries, split="test", manifest_path=manifest)
    assert "8 s streams" in markdown
    assert "12 s streams" not in markdown
    assert "`stream` = 8 s streams" in markdown


# ---------------------------------------------------------------------------
# Corpus provenance
# ---------------------------------------------------------------------------


def _manifest_with(tmp_path: Path, name: str, rows: list[dict]) -> Path:
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_detect_provenance_synthetic(tmp_path: Path) -> None:
    rows = [
        {"item_id": "synth_siren_wail_000__clip_clean", "siren_type": "wail", "noise_type": None},
        {"item_id": "synth_noise_white_000__noise_stream", "siren_type": None, "noise_type": "white"},
    ]
    assert detect_provenance(_manifest_with(tmp_path, "s.jsonl", rows)) == "synthetic"


def test_detect_provenance_public_and_mixed(tmp_path: Path) -> None:
    public_rows = [
        {"item_id": "ambulance_001", "siren_type": "public", "noise_type": None},
        {"item_id": "road_002", "siren_type": None, "noise_type": "public"},
    ]
    assert detect_provenance(_manifest_with(tmp_path, "p.jsonl", public_rows)) == "public"

    mixed = public_rows + [
        {"item_id": "synth_siren_yelp_001__clip_clean", "siren_type": "yelp", "noise_type": None}
    ]
    assert detect_provenance(_manifest_with(tmp_path, "m.jsonl", mixed)) == "mixed"


def test_synthetic_report_is_banner_wrapped(tmp_path: Path) -> None:
    """The README forbids presenting synthetic numbers as benchmark evidence."""
    manifest = _manifest(tmp_path)  # items are not synth_*, but no 'public' tag either
    markdown = render_markdown(_summaries(tmp_path), split="test", manifest_path=manifest)
    head = markdown.split("### Operating points")[0]
    assert "not benchmark evidence" in head
    assert "synthetic fallback corpus" in head
    assert "corpus: **synthetic**" in head


def test_public_report_states_the_leakage_exclusion(tmp_path: Path) -> None:
    manifest = _manifest_with(
        tmp_path,
        "public.jsonl",
        [
            {"item_id": "s1", "source_id": "public_siren_0000", "split": "test",
             "mode": "clip", "label": 1, "siren_type": "public", "duration_s": 3.0},
            {"item_id": "n1", "source_id": "public_noise_0000", "split": "test",
             "mode": "clip", "label": 0, "noise_type": "public", "duration_s": 3.0},
        ],
    )
    markdown = render_markdown(
        _summaries(tmp_path), split="test", manifest_path=manifest, provenance="public"
    )
    assert "1 siren + 1 road-noise source recordings" in markdown
    assert "training manifest" in markdown
    assert "excluded before splitting" in markdown


def test_public_report_has_no_banner(tmp_path: Path) -> None:
    manifest = _manifest_with(
        tmp_path,
        "public.jsonl",
        [
            {"item_id": "item_0", "split": "test", "mode": "clip", "label": 1,
             "siren_type": "public", "noise_type": None},
        ],
    )
    markdown = render_markdown(
        _summaries(tmp_path), split="test", manifest_path=manifest, provenance="public"
    )
    assert "not benchmark evidence" not in markdown
    assert "corpus: **public**" in markdown


def test_mixed_report_warns(tmp_path: Path) -> None:
    markdown = render_markdown(
        _summaries(tmp_path), split="test", provenance="mixed"
    )
    assert "Corpus is mixed" in markdown


# ---------------------------------------------------------------------------
# Device metrics loader
# ---------------------------------------------------------------------------


def test_load_device_metrics(tmp_path: Path) -> None:
    pending = tmp_path / "device.json"
    pending.write_text(json.dumps({"status": "PENDING"}), encoding="utf-8")
    assert load_device_metrics(pending) is None

    measured = tmp_path / "measured.json"
    measured.write_text(json.dumps({"status": "ok", "x": 1}), encoding="utf-8")
    assert load_device_metrics(measured)["x"] == 1

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert load_device_metrics(broken) is None
    assert load_device_metrics(tmp_path / "missing.json") is None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_report.py"), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
    )


def test_make_report_cli(tmp_path: Path) -> None:
    manifest, raw = _fixture(tmp_path)
    out_md = tmp_path / "docs" / "results.md"

    result = _run_cli(
        "--manifest", str(manifest),
        "--split", "test",
        "--raw", str(raw),
        "--out", str(out_md),
        "--tables", str(tmp_path / "tables"),
        "--plots", str(tmp_path / "plots"),
        "--device-metrics", str(tmp_path / "no_device.json"),
    )
    assert result.returncode == 0, result.stderr

    text = out_md.read_text()
    assert "## Quality by evaluation mode" in text
    assert "PENDING" in text
    # plot links must resolve from the doc's own directory
    assert "![Latency CDF](../plots/latency_cdf.png)" in text
    assert (tmp_path / "tables" / "quality.csv").is_file()
    assert (tmp_path / "plots" / "pr_curve.png").is_file()


def test_make_report_cli_no_results(tmp_path: Path) -> None:
    manifest, _ = _fixture(tmp_path)
    result = _run_cli(
        "--manifest", str(manifest),
        "--split", "test",
        "--raw", str(tmp_path / "empty"),
        "--out", str(tmp_path / "out.md"),
        "--tables", str(tmp_path / "tables"),
        "--plots", str(tmp_path / "plots"),
    )
    assert result.returncode == 1
    assert "no results CSVs" in result.stderr


def test_make_report_cli_require_all(tmp_path: Path) -> None:
    manifest, raw = _fixture(tmp_path)
    (raw / "ml_test_raw.csv").unlink()
    result = _run_cli(
        "--manifest", str(manifest),
        "--split", "test",
        "--raw", str(raw),
        "--out", str(tmp_path / "out.md"),
        "--tables", str(tmp_path / "tables"),
        "--plots", str(tmp_path / "plots"),
        "--require-all",
    )
    assert result.returncode == 1
    assert "ml_test_raw.csv" in result.stderr
