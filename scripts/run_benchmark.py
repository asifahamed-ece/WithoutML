#!/usr/bin/env python3
"""CLI: run the WithoutML benchmark on a manifest split.

Example::

    PYTHONPATH=src python scripts/run_benchmark.py \
        --manifest corpus/manifests/benchmark_v1.jsonl \
        --split test --detector both --out results/raw
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from withoutml.benchmark import run_benchmark, summarise
from withoutml.dsp_detector import DspDetector
from withoutml.ml_detector import MlDetector


def _make_dsp(params_path: Path | None) -> DspDetector:
    if params_path is not None:
        return DspDetector.from_params(params_path)
    return DspDetector.from_params()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    parser.add_argument("--detector", required=True, choices=["ml", "dsp", "both"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--params", type=Path, default=None)
    parser.add_argument(
        "--operating-point",
        default="default",
        choices=["default", "raw"],
        help=(
            "'default' uses each detector's debounced decision; 'raw' uses the "
            "per-block classification (ML: no 4/3 vote), needed for clips "
            "shorter than the 4.16 s vote window"
        ),
    )
    args = parser.parse_args(argv)

    if not args.manifest.is_file():
        print(
            f"ERROR: manifest not found: {args.manifest}\n"
            "Build it first: PYTHONPATH=src python corpus/build_corpus.py "
            "--raw corpus/raw --out corpus/processed "
            "--manifest corpus/manifests/benchmark_v1.jsonl",
            file=sys.stderr,
        )
        return 1

    wanted = ["ml", "dsp"] if args.detector == "both" else [args.detector]
    for name in wanted:
        try:
            detector = MlDetector() if name == "ml" else _make_dsp(args.params)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        csv_path = run_benchmark(
            detector=detector,
            manifest_path=args.manifest,
            split=args.split,
            out_dir=args.out,
            detector_name=name,
            operating_point=args.operating_point,
        )
        summary = summarise(csv_path, manifest_path=args.manifest)
        overall = summary["overall"] or {}
        latency = summary["latency"]

        print(f"--- {name} ({args.split}, n={summary['n_items']}) ---")
        print(
            "  F1={f1}  precision={p}  recall={r}".format(
                f1=_fmt(overall.get("f1")),
                p=_fmt(overall.get("precision")),
                r=_fmt(overall.get("recall")),
            )
        )
        print(
            "  false alarms/hour={fa}  noise hours={h}".format(
                fa=_fmt(summary["false_alarms_per_hour"]),
                h=_fmt(summary["noise_hours"]),
            )
        )
        if latency["n"]:
            print(
                "  latency median={median}  p95={p95}  (n={n})".format(
                    median=_fmt(latency["median"]),
                    p95=_fmt(latency["p95"]),
                    n=latency["n"],
                )
            )
        else:
            print("  latency: no detected streams")
        print(f"  csv: {csv_path}")
    return 0


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


if __name__ == "__main__":
    sys.exit(main())
