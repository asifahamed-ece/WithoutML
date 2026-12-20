#!/usr/bin/env python3
"""Tune DSP siren detector parameters on the manifest dev split.

Grid-searches the harmonic scoring reference and the temporal
state-machine parameters. The winner has the highest siren recall among
candidates whose false-alarm rate on noise items stays within
``--max-false-alarm-rate`` (mean stream latency breaks ties). F1 is
reported but not optimised: the corpus is mostly sirens, so a detector
that always fires scores a high F1. The chosen :class:`DspConfig` plus a
``_meta`` block is written to ``configs/dsp_params.json``.

Guards
------
* ``--split test`` is refused with ``SystemExit("refusing to tune on test")``.
* Only rows whose ``split == "dev"`` are scored; any other row in the
  manifest is ignored and reported.
* Frame features are extracted once per dev item; the grid only rescores
  them and re-runs ``run_state_machine``.

Usage::

    PYTHONPATH=src python scripts/tune_dsp.py \\
        --manifest corpus/manifests/benchmark_v1.jsonl \\
        --split dev --out configs/dsp_params.json [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(REPO_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from withoutml.benchmark import load_audio, resolve_audio_path  # noqa: E402
from withoutml.corpus import build_synthetic_corpus, write_manifest  # noqa: E402
from withoutml.dsp_detector import (  # noqa: E402
    DspConfig,
    frame_features_stream,
    rescore_features,
    run_state_machine,
)


# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------

# conf_off and sustain_off_frames are not searched: they only affect when a
# detection ends, and scoring looks at the first detection of each item.
FULL_GRID = {
    "harm_ref": [12.0, 16.0, 20.0, 24.0],
    "conf_on": [0.55, 0.65, 0.75],
    "ema_alpha": [0.05, 0.1, 0.25],
    "sustain_on_frames": [3, 10, 20],
    # min_span_hz = 0 would disable the steady-tone gate; the DSP contract
    # requires steady tones to be rejected, so it is never a candidate.
    "min_span_hz": [80.0, 160.0],
    "span_window_frames": [50, 100],
}

QUICK_GRID = {name: [getattr(DspConfig(), name)] for name in FULL_GRID}

DEFAULT_MAX_FALSE_ALARM_RATE = 0.05


def _build_param_grid(quick: bool = False) -> list[dict]:
    """Cartesian product of the parameter grid.

    ``--quick`` uses a single-point grid (the defaults) for a smoke run.
    """
    axes = QUICK_GRID if quick else FULL_GRID
    grid: list[dict] = [{}]
    for name, values in axes.items():
        grid = [{**cand, name: value} for cand in grid for value in values]
    return grid


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    def _ratio(num: float, den: float) -> float:
        return float(num / den) if den > 0 else 0.0

    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


# ---------------------------------------------------------------------------
# Dev-row feature extraction (once per item)
# ---------------------------------------------------------------------------


def _load_dev_items(
    manifest_path: Path, cfg: DspConfig, audio_root: Path | None = None
) -> list[dict]:
    """Read dev rows and extract frame features once per item."""
    rows: list[dict] = []
    with open(manifest_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    dev_rows = [r for r in rows if r.get("split") == "dev"]
    if len(dev_rows) != len(rows):
        print(
            f"INFO: ignoring {len(rows) - len(dev_rows)} non-dev rows; "
            f"scoring {len(dev_rows)} dev rows"
        )
    if not dev_rows:
        raise SystemExit("ERROR: manifest has no dev-split rows to tune on")

    items: list[dict] = []
    for record in dev_rows:
        path = resolve_audio_path(record, manifest_path, audio_root=audio_root)
        pcm = load_audio(path, sr=cfg.sample_rate)
        times_s, features = frame_features_stream(pcm, cfg)
        items.append(
            {
                "item_id": record["item_id"],
                "label": int(record["label"]),
                "mode": record.get("mode", "clip"),
                "onset_s": record.get("onset_s"),
                "times_s": np.asarray(times_s, dtype=float),
                "features": features,
            }
        )
    return items


def _score_candidate(
    items: list[dict], cfg: DspConfig
) -> dict[str, float | int]:
    """Item-level score for one candidate.

    A stream that fires before its siren starts is a miss, not a detection:
    the detector reacted to the noise bed.
    """
    tp = fp = fn = tn = n_early = 0
    latencies: list[float] = []
    for item in items:
        decisions = run_state_machine(rescore_features(item["features"], cfg), cfg)
        fired = np.flatnonzero(decisions)
        detected = fired.size > 0
        if item["label"] == 0:
            fp += detected
            tn += not detected
            continue

        latency = None
        if detected and item["mode"] == "stream" and item["onset_s"] is not None:
            latency = float(item["times_s"][fired[0]]) - float(item["onset_s"])
            if latency < 0.0:
                n_early += 1
                detected = False
        tp += detected
        fn += not detected
        if detected and latency is not None:
            latencies.append(latency)

    metrics = _prf(tp, fp, fn)
    far = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "tn": tn,
        "n_early": n_early,
        "false_alarm_rate": far,
        "balanced_accuracy": 0.5 * (metrics["recall"] + 1.0 - far),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "mean_latency_s": float(np.mean(latencies)) if latencies else float("nan"),
        "n_latencies": len(latencies),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tune DSP siren detector parameters")
    parser.add_argument("--manifest", required=True, help="Manifest JSONL path")
    parser.add_argument(
        "--split",
        required=True,
        choices=["dev", "test"],
        help="Split to tune on (test is refused)",
    )
    parser.add_argument(
        "--out",
        default="configs/dsp_params.json",
        help="Output params JSON path",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use the single-point default grid (fast smoke run)",
    )
    parser.add_argument(
        "--audio-root",
        default=None,
        help="Optional root directory for manifest audio paths",
    )
    parser.add_argument(
        "--max-false-alarm-rate",
        type=float,
        default=DEFAULT_MAX_FALSE_ALARM_RATE,
        help="Largest fraction of noise items allowed to trigger",
    )
    args = parser.parse_args(argv)

    if args.split == "test":
        raise SystemExit("refusing to tune on test")

    manifest_path = Path(args.manifest)
    out_path = Path(args.out)
    audio_root = Path(args.audio_root) if args.audio_root else None

    if not manifest_path.exists():
        print(
            f"WARN: manifest not found at {manifest_path}; building synthetic corpus"
        )
        processed_dir = REPO_ROOT / "corpus" / "processed"
        processed_dir.mkdir(parents=True, exist_ok=True)
        records = build_synthetic_corpus(processed_dir, seed=42)
        write_manifest(records, manifest_path)
        print(f"WARN: wrote {len(records)} synthetic rows to {manifest_path}")

    base_cfg = DspConfig()
    print(f"Extracting frame features for dev rows of {manifest_path} ...")
    items = _load_dev_items(manifest_path, base_cfg, audio_root=audio_root)
    print(f"  extracted features for {len(items)} dev items")

    grid = _build_param_grid(quick=args.quick)
    print(f"Grid size: {len(grid)} candidates")

    best: dict | None = None
    best_cfg: DspConfig | None = None
    for idx, cand in enumerate(grid):
        cfg = replace(base_cfg, **cand)
        score = _score_candidate(items, cfg)
        score["grid_idx"] = idx
        if best is None or _is_better(score, best, args.max_false_alarm_rate):
            best = score
            best_cfg = cfg
        if (idx + 1) % max(1, len(grid) // 10) == 0 or idx == 0:
            print(
                f"  {idx + 1}/{len(grid)} best recall={best['recall']:.4f} "
                f"false alarms={best['false_alarm_rate']:.4f} "
                f"lat={best['mean_latency_s']:.3f}s"
            )

    assert best is not None and best_cfg is not None

    out_dict = best_cfg.to_json()
    out_dict["_meta"] = {
        "tuned_on": "dev",
        "manifest": str(manifest_path),
        "n_items": len(items),
        "grid_size": len(grid),
        "quick": bool(args.quick),
        "dev_f1": best["f1"],
        "dev_precision": best["precision"],
        "dev_recall": best["recall"],
        "dev_tp": best["tp"],
        "dev_fp": best["fp"],
        "dev_fn": best["fn"],
        "dev_tn": best["tn"],
        "dev_early": best["n_early"],
        "dev_false_alarm_rate": best["false_alarm_rate"],
        "dev_balanced_accuracy": best["balanced_accuracy"],
        "max_false_alarm_rate": args.max_false_alarm_rate,
        "mean_latency_s": (
            None if np.isnan(best["mean_latency_s"]) else best["mean_latency_s"]
        ),
        "seed": 42,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provenance": (
            "scripts/tune_dsp.py --quick"
            if args.quick
            else "scripts/tune_dsp.py"
        ),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out_dict, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"\nWrote {out_path}")
    print(
        f"dev_f1={best['f1']:.4f} dev_precision={best['precision']:.4f} "
        f"dev_recall={best['recall']:.4f} "
        f"dev_false_alarm_rate={best['false_alarm_rate']:.4f} "
        f"dev_balanced_accuracy={best['balanced_accuracy']:.4f} "
        f"mean_latency_s={best['mean_latency_s']:.3f}"
    )
    if best["false_alarm_rate"] > args.max_false_alarm_rate:
        print("WARN: no candidate met the false-alarm cap; wrote the lowest one")
    for key, value in out_dict.items():
        if not key.startswith("_"):
            print(f"  {key}: {value}")
    return 0


def _is_better(candidate: dict, incumbent: dict, max_far: float) -> bool:
    """Within the false-alarm cap beats outside it; then higher recall, lower
    mean latency (missing latency last) and grid order. When neither meets
    the cap, the lower false-alarm rate wins first."""
    cand_far, inc_far = candidate["false_alarm_rate"], incumbent["false_alarm_rate"]
    if (cand_far <= max_far) != (inc_far <= max_far):
        return cand_far <= max_far
    if cand_far > max_far and cand_far != inc_far:
        return cand_far < inc_far
    if candidate["recall"] != incumbent["recall"]:
        return candidate["recall"] > incumbent["recall"]

    def _lat_key(score: dict) -> float:
        lat = score["mean_latency_s"]
        return float("inf") if np.isnan(lat) else float(lat)

    cand_lat, inc_lat = _lat_key(candidate), _lat_key(incumbent)
    if cand_lat != inc_lat:
        return cand_lat < inc_lat
    return candidate["grid_idx"] < incumbent["grid_idx"]


if __name__ == "__main__":
    raise SystemExit(main())
