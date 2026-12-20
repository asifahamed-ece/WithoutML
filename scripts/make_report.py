#!/usr/bin/env python3
"""Generate ``docs/results_v1.md``, ``results/tables/*.csv`` and plots.

Reads the results CSVs produced by ``scripts/run_benchmark.py`` and writes
the comparison document plus its tables and plots:

* ``docs/results_v1.md`` — measured ML-vs-DSP comparison
* ``results/tables/{quality,false_alarms_latency,by_snr,by_mode,by_siren_type}.csv``
* ``results/plots/{recall_vs_snr,pr_curve,latency_cdf}.png``

Three operating points are reported (see :mod:`withoutml.report`):
ML with the firmware vote (``ml``), ML raw per-block (``ml-raw``) and the
hand-written DSP detector (``dsp``).

Example::

    PYTHONPATH=src python scripts/make_report.py \\
        --manifest corpus/manifests/benchmark_v1.jsonl --split test
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(REPO_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from withoutml.report import (  # noqa: E402
    detect_provenance,
    load_device_metrics,
    load_summary,
    render_markdown,
    write_plots,
    write_tables,
)

#: (report name, results-CSV detector, operating point, display label)
VARIANTS = (
    ("ml", "ml", "default", "INT8 CNN (system vote)"),
    ("ml-raw", "ml", "raw", "INT8 CNN (raw block)"),
    ("dsp", "dsp", "default", "Hand-written DSP"),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=["dev", "test"])
    parser.add_argument(
        "--raw",
        type=Path,
        default=REPO_ROOT / "results" / "raw",
        help="directory holding <detector>_<split>_<operating_point>.csv files",
    )
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "docs" / "results_v1.md"
    )
    parser.add_argument(
        "--tables", type=Path, default=REPO_ROOT / "results" / "tables"
    )
    parser.add_argument(
        "--plots", type=Path, default=REPO_ROOT / "results" / "plots"
    )
    parser.add_argument(
        "--device-metrics",
        type=Path,
        default=REPO_ROOT / "results" / "device_metrics.json",
    )
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="fail when any operating point is missing instead of warning",
    )
    args = parser.parse_args(argv)

    summaries = []
    missing: list[str] = []
    for name, detector, operating_point, label in VARIANTS:
        csv_path = args.raw / f"{detector}_{args.split}_{operating_point}.csv"
        if not csv_path.is_file():
            missing.append(csv_path.name)
            print(f"WARN: missing results CSV {csv_path}", file=sys.stderr)
            continue
        summaries.append(
            load_summary(
                csv_path,
                args.split,
                name,
                args.manifest,
                operating_point=operating_point,
                label=label,
            )
        )

    if not summaries:
        print(
            f"ERROR: no results CSVs found under {args.raw} for split "
            f"{args.split}; run scripts/run_benchmark.py first",
            file=sys.stderr,
        )
        return 1
    if missing and args.require_all:
        print(f"ERROR: missing operating points: {', '.join(missing)}", file=sys.stderr)
        return 1

    tables = write_tables(summaries, args.tables)
    plots = write_plots(summaries, args.plots)

    plot_rel = Path(os.path.relpath(args.plots.resolve(), args.out.resolve().parent))
    provenance = detect_provenance(args.manifest)
    markdown = render_markdown(
        summaries,
        split=args.split,
        manifest_path=args.manifest,
        plot_dir=plot_rel,
        device_metrics=load_device_metrics(args.device_metrics),
        provenance=provenance,
    )
    print(f"manifest provenance: {provenance}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown, encoding="utf-8")

    print(f"wrote {args.out}")
    for kind, path in tables.items():
        print(f"  table {kind}: {path}")
    for kind, path in plots.items():
        print(f"  plot  {kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
