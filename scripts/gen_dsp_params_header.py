#!/usr/bin/env python3
"""Generate ``firmware/src/dsp_params.h`` from ``configs/dsp_params.json``.

The JSON is produced by ``scripts/tune_dsp.py`` (Task 6).  Every
:class:`withoutml.dsp_detector.DspConfig` field becomes an
``RP_DSP_<FIELD>`` macro consumed by ``firmware/src/siren_dsp.h``;
the file is deterministic so ``--check`` can be used as a drift guard.

Usage::

    python scripts/gen_dsp_params_header.py
    python scripts/gen_dsp_params_header.py --check
    python scripts/gen_dsp_params_header.py --json other.json --out other.h
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = REPO_ROOT / "configs" / "dsp_params.json"
DEFAULT_OUT = REPO_ROOT / "firmware" / "src" / "dsp_params.h"

# (field name, C type) in the order of the siren_dsp_config_t struct.
FIELDS: list[tuple[str, str]] = [
    ("sample_rate", "int"),
    ("frame_size", "int"),
    ("hop_size", "int"),
    ("rms_min", "float"),
    ("band_low_hz", "float"),
    ("band_high_hz", "float"),
    ("f0_min_hz", "float"),
    ("f0_max_hz", "float"),
    ("harmonics", "int"),
    ("harm_ref", "float"),
    ("snr_min_db", "float"),
    ("snr_ref_db", "float"),
    ("pre_emph", "float"),
    ("ema_alpha", "float"),
    ("conf_on", "float"),
    ("conf_off", "float"),
    ("sustain_on_frames", "int"),
    ("sustain_off_frames", "int"),
    ("track_keep_ratio", "float"),
    ("track_max_step_bins", "int"),
    ("track_max_gap_frames", "int"),
    ("min_glide_hz", "float"),
    ("glide_hold_frames", "int"),
    ("glide_min_raw_conf", "float"),
    ("gate_steady_tones", "bool"),
]


def _format_value(value, ctype: str) -> str:
    if ctype == "bool":
        return "1" if bool(value) else "0"
    if ctype == "int":
        return str(int(value))
    # float: always emit a float literal so C arithmetic stays single-precision.
    text = f"{float(value):.6g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text + "f"


def generate_header(params: dict, source_name: str = "dsp_params.json") -> str:
    """Return the header text for one ``DspConfig`` dict (plus ``_meta``)."""
    meta = params.get("_meta") or {}
    tuned_on = meta.get("tuned_on", "unknown")
    dev_f1 = meta.get("dev_f1", "unknown")
    provenance = meta.get("provenance", "unknown")
    timestamp = meta.get("timestamp", "unknown")
    manifest = meta.get("manifest", "unknown")

    lines = [
        "/*",
        " * Auto-generated file. Do not edit by hand.",
        f" * Generated from {source_name} (tuned_on: {tuned_on})",
        f" * dev_f1: {dev_f1}  |  provenance: {provenance}",
        f" * manifest: {manifest}",
        f" * timestamp: {timestamp}",
        " * Regenerate with: python scripts/gen_dsp_params_header.py",
        " */",
        "",
        "#pragma once",
        "",
    ]

    for name, ctype in FIELDS:
        if name not in params:
            raise ValueError(f"missing DspConfig field {name!r} in {source_name}")
        macro = f"RP_DSP_{name.upper()}"
        lines.append(f"#define {macro} {_format_value(params[name], ctype)}")

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if the header on disk differs from the generated one",
    )
    args = parser.parse_args(argv)

    if not args.json.exists():
        print(
            f"error: {args.json} not found; run scripts/tune_dsp.py first",
            file=sys.stderr,
        )
        return 2

    params = json.loads(args.json.read_text(encoding="utf-8"))
    try:
        generated = generate_header(params, source_name=args.json.name)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.check:
        if not args.out.exists():
            print(f"error: {args.out} does not exist", file=sys.stderr)
            return 1
        on_disk = args.out.read_text(encoding="utf-8")
        if on_disk == generated:
            print(f"{args.out} is up to date")
            return 0
        gen_lines = generated.splitlines()
        disk_lines = on_disk.splitlines()
        for idx in range(max(len(gen_lines), len(disk_lines))):
            g = gen_lines[idx] if idx < len(gen_lines) else "<missing>"
            d = disk_lines[idx] if idx < len(disk_lines) else "<missing>"
            if g != d:
                print(
                    f"{args.out}: first difference at line {idx + 1}:\n"
                    f"  expected: {g}\n"
                    f"  on disk : {d}",
                    file=sys.stderr,
                )
                break
        print(
            "header is stale; run: python scripts/gen_dsp_params_header.py",
            file=sys.stderr,
        )
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(generated, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
