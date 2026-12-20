"""Parse RP_PERF serial logs from ESP32-S3 device metrics.

Firmware prints single-line records prefixed with ``RP_PERF`` at 115200 baud.
This module provides:

* ``parse_log(text)`` — parse a raw text stream into a per-env aggregated result.
* ``aggregate(records)`` — aggregate a list of parsed record dicts into the
  structured result (pure function, no I/O).
* A CLI entry point ``parse_device_metrics.py``.

Typical record types (prefix RP_PERF):

  RP_PERF boot env=<ml|dsp> free_heap=<bytes> min_free_heap=<bytes> stack_main=<bytes> reset_reason=<str> cpu_mhz=<int>
  RP_PERF bench ...  same fields as block, from the built-in test vectors
  RP_PERF block env=<ml|dsp> idx=<n> kind=<ml_block|dsp_block> us=<int> rms=<float> score=<float> decision=<0|1>
  RP_PERF fft  env=<ml|dsp> idx=<n> us=<int>
  RP_PERF flash env=<ml|dsp> app_bytes=<int> free_bytes=<int>
  RP_PERF done env=<ml|dsp> blocks=<n> mean_us=<float> p95_us=<float> max_us=<float>
"""

from __future__ import annotations

from pathlib import Path

import argparse
import json
import re
import sys
from collections import defaultdict
from statistics import median
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Regexps
# ---------------------------------------------------------------------------

_RP_PERF_PREFIX = re.compile(r"^RP_PERF\s+", re.ASCII)
# Match key=value where value is non-whitespace (covers ints, floats, and strings like env=ml)
_KEY_VAL_RE = re.compile(r"(?P<key>\w+)=(?P<value>\S+)", re.ASCII)

VALID_TYPES = {"boot", "block", "bench", "fft", "flash", "done"}

#: Older logs without ``cpu_mhz`` predate the 160 MHz fix and assumed this.
DEFAULT_CPU_MHZ = 240
#: Both detectors are timed per 16640-sample block at 16 kHz.
BLOCK_AUDIO_S = 1.04


def _parse_one_line(line: str) -> Optional[dict[str, Any]]:
    """Parse a single line into a record dict, or return ``None`` if not RP_PERF.

    Returns None both when the line does not start with ``RP_PERF`` and when it
    starts with ``RP_PERF`` but is too malformed to interpret (e.g. missing type).
    Malformed RP_PERF lines are counted by the caller if desired.
    """
    if not _RP_PERF_PREFIX.match(line):
        return None

    # Strip the ``RP_PERF`` prefix and extract the record type
    after_prefix = _RP_PERF_PREFIX.sub("", line, count=1).strip()
    if not after_prefix:
        return None

    tokens = after_prefix.split(None, 1)  # split on first whitespace
    rec_type = tokens[0] if tokens else ""
    body = after_prefix[len(rec_type):].strip() if tokens else after_prefix

    kv: dict[str, Any] = {"type": rec_type}

    for m in _KEY_VAL_RE.finditer(body):
        key = m.group("key")
        rawval = m.group("value")
        # Try to coerce to int, then float; otherwise keep as string
        try:
            iv = int(rawval)
            kv[key] = iv
        except ValueError:
            try:
                fv = float(rawval)
                kv[key] = fv
            except ValueError:
                kv[key] = rawval  # keep as string (e.g. env=ml, reset_reason=power_on)

    # The type must be one of the valid types
    if kv.get("type") not in VALID_TYPES:
        # Malformed RP_PERF line (garbage type) — caller can count it
        return None

    return kv


def parse_log(text: str) -> dict:
    """Parse a raw text stream and return a per-env aggregated result dict.

    Parameters:
        text: Raw string possibly containing many lines, only RP_PERF lines are
              honoured; everything else is ignored (including non-RP_PERF lines).

    Returns:
        dict with structure::

            {
                "status": "ok" | "PENDING",
                "reason": "string (empty when status ok)",
                "boot_ml":     {free_heap, min_free_heap, stack_main, reset_reason},
                "boot_dsp":    {free_heap, min_free_heap, stack_main, reset_reason},
                "blocks_ml":   {count, mean_us, median_us, p95_us, max_us, kind_counts, ...ms, ...cycles},
                "blocks_dsp":  same as blocks_ml,
                "fft_ml":      {count, mean_us, p95_us, max_us, ...ms, ...cycles},
                "fft_dsp":     same as fft_ml,
                "flash_ml":    {app_bytes, free_bytes} | None,
                "flash_dsp":   {app_bytes, free_bytes} | None,
                "done_ml":     {blocks, mean_us, p95_us, max_us, ...ms, ...cycles} | None,
                "done_dsp":    same as done_ml,
                "malformed_lines": int,
            }

        Timing aggregates (mean_us, median_us, p95_us, max_us) are also expressed
        in ms (``_ms``) and cycles at 240 MHz (``_cycles``, ``cycles = us * 240``).
        All values plain Python int/float — no numpy types leak.
    """
    # ------------------------------------------------------------------
    # 1. Split into lines, normalise CRLF, skip empties
    # ------------------------------------------------------------------
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    records: list[dict[str, Any]] = []
    malformed_lines = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        parsed = _parse_one_line(stripped)
        if parsed is None:
            # If the line started with "RP_PERF " but couldn't be parsed,
            # count it as malformed. Lines that genuinely have no RP_PERF
            # prefix are just noise (ignored, not counted).
            if _RP_PERF_PREFIX.match(stripped):
                malformed_lines += 1
            continue
        records.append(parsed)

    # ------------------------------------------------------------------
    # 2. No valid records -> PENDING
    # ------------------------------------------------------------------
    if not records:
        return {
            "status": "PENDING",
            "reason": "no RP_PERF data found",
            "malformed_lines": malformed_lines,
        }

    # ------------------------------------------------------------------
    # 3. Partition records by env and type
    # ------------------------------------------------------------------
    envs: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        env = rec.get("env", "")
        if env in ("ml", "dsp"):
            envs[env].append(rec)

    # ------------------------------------------------------------------
    # 4. Helper: compute mean/median/p95/max for a list of float us values
    # ------------------------------------------------------------------
    def _stats(values: list[float]) -> dict[str, float]:
        if not values:
            return {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
        sorted_vals = sorted(values)
        n = len(sorted_vals)
        mean_val = sum(sorted_vals) / n
        # median
        if n % 2 == 1:
            med_val = float(sorted_vals[n // 2])
        else:
            med_val = (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2.0
        # p95 via linear interpolation (numpy-compatible)
        k = (n - 1) * 0.95
        lo = int(k)
        hi = lo + 1
        if hi >= n:
            p95_val = float(sorted_vals[-1])
        else:
            p95_val = sorted_vals[lo] + (k - lo) * (sorted_vals[hi] - sorted_vals[lo])
        max_val = max(sorted_vals)
        return {"mean": mean_val, "median": med_val, "p95": p95_val, "max": max_val}

    # ------------------------------------------------------------------
    # 5. Build the result dict
    # ------------------------------------------------------------------
    result: dict[str, Any] = {"status": "ok", "malformed_lines": malformed_lines}

    # --- boot: last boot record per env ---
    for env in ("ml", "dsp"):
        boot_recs = [r for r in records if r.get("type") == "boot" and r.get("env") == env]
        if boot_recs:
            last = boot_recs[-1]
            result[f"boot_{env}"] = {
                "free_heap": int(last["free_heap"]),
                "min_free_heap": int(last["min_free_heap"]),
                "stack_main": int(last["stack_main"]),
                "reset_reason": str(last["reset_reason"]),
                "cpu_mhz": int(last.get("cpu_mhz", DEFAULT_CPU_MHZ)),
            }
        else:
            result[f"boot_{env}"] = {
                "free_heap": 0,
                "min_free_heap": 0,
                "stack_main": 0,
                "reset_reason": "",
                "cpu_mhz": DEFAULT_CPU_MHZ,
            }
    mhz = {env: result[f"boot_{env}"]["cpu_mhz"] for env in ("ml", "dsp")}

    # --- block: aggregate per env, kind breakdown ---
    sections = [(e, t, n) for t, n in (("block", "blocks"), ("bench", "bench"))
                for e in ("ml", "dsp")]
    for env, rec_type, name in sections:
        block_recs = [r for r in records if r.get("type") == rec_type and r.get("env") == env]
        us_vals = [float(r["us"]) for r in block_recs]

        # kind counts
        kind_counts: dict[str, int] = {"ml_block": 0, "dsp_block": 0, "dsp_frame": 0}
        for r in block_recs:
            k = r.get("kind", "")
            if k in kind_counts:
                kind_counts[k] += 1

        s = _stats(us_vals) if us_vals else {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}

        result[f"{name}_{env}"] = {
            "count": len(block_recs),
            "mean_us": s["mean"],
            "median_us": s["median"],
            "p95_us": s["p95"],
            "max_us": s["max"],
            "kind_counts": kind_counts,
            "cpu_load_percent": round(100.0 * s["mean"] / (BLOCK_AUDIO_S * 1e6), 3),
            "mean_ms": round(s["mean"] / 1000.0, 6),
            "median_ms": round(s["median"] / 1000.0, 6),
            "p95_ms": round(s["p95"] / 1000.0, 6),
            "max_ms": round(s["max"] / 1000.0, 6),
            "mean_cycles": int(s["mean"] * mhz[env]),
            "median_cycles": int(s["median"] * mhz[env]),
            "p95_cycles": int(s["p95"] * mhz[env]),
            "max_cycles": int(s["max"] * mhz[env]),
        }

    # --- fft ---
    for env in ("ml", "dsp"):
        fft_recs = [r for r in records if r.get("type") == "fft" and r.get("env") == env]
        us_vals = [float(r["us"]) for r in fft_recs]

        s = _stats(us_vals) if us_vals else {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}

        result[f"fft_{env}"] = {
            "count": len(fft_recs),
            "mean_us": s["mean"],
            "p95_us": s["p95"],
            "max_us": s["max"],
            "mean_ms": round(s["mean"] / 1000.0, 6),
            "p95_ms": round(s["p95"] / 1000.0, 6),
            "max_ms": round(s["max"] / 1000.0, 6),
            "mean_cycles": int(s["mean"] * mhz[env]),
            "p95_cycles": int(s["p95"] * mhz[env]),
            "max_cycles": int(s["max"] * mhz[env]),
        }

    # --- flash ---
    for env in ("ml", "dsp"):
        flash_recs = [r for r in records if r.get("type") == "flash" and r.get("env") == env]
        if flash_recs:
            last = flash_recs[-1]
            result[f"flash_{env}"] = {
                "app_bytes": int(last["app_bytes"]),
                "free_bytes": int(last["free_bytes"]),
            }
        else:
            result[f"flash_{env}"] = None

    # --- done ---
    for env in ("ml", "dsp"):
        done_recs = [r for r in records if r.get("type") == "done" and r.get("env") == env]
        if done_recs:
            # done records use mean_us/p95_us/max_us (not us)
            mv_vals = [float(r["mean_us"]) for r in done_recs]
            p95_vals = [float(r["p95_us"]) for r in done_recs]
            mx_vals = [float(r["max_us"]) for r in done_recs]
            # The ``blocks`` field comes from the last record's ``blocks`` value
            last = done_recs[-1]
            n = len(done_recs)
            # mean of means
            mean_val = sum(mv_vals) / n
            # median of means (linear interpolation)
            sorted_mv = sorted(mv_vals)
            if n % 2 == 1:
                med_val = float(sorted_mv[n // 2])
            else:
                med_val = (sorted_mv[n // 2 - 1] + sorted_mv[n // 2]) / 2.0
            # p95 of the means
            k = (n - 1) * 0.95
            lo = int(k)
            hi = lo + 1
            if hi >= n:
                p95_val = float(max(mx_vals))
            else:
                p95_val = sorted_mv[lo] + (k - lo) * (sorted_mv[hi] - sorted_mv[lo])
            max_val = max(mx_vals)
            result[f"done_{env}"] = {
                "blocks": int(last["blocks"]),
                "mean_us": mean_val,
                "p95_us": p95_val,
                "max_us": max_val,
                "mean_ms": round(mean_val / 1000.0, 6),
                "p95_ms": round(p95_val / 1000.0, 6),
                "max_ms": round(max_val / 1000.0, 6),
                "mean_cycles": int(mean_val * mhz[env]),
                "p95_cycles": int(p95_val * mhz[env]),
                "max_cycles": int(max_val * mhz[env]),
            }
        else:
            result[f"done_{env}"] = None

    return result


# ---------------------------------------------------------------------------
# ``aggregate`` — pure function over already-parsed record dicts
# ---------------------------------------------------------------------------

def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate a list of already-parsed record dicts into the structured result.

    This is a pure function (no I/O) that re-uses the same aggregation logic
    as ``parse_log``, but operates on a list of dicts that were previously
    produced by the line-parser.  This is useful for testing or for callers
    who have already extracted RP_PERF records from some other source.

    Parameters:
        records: List of dicts as returned by the internal line-parser (i.e.
                 each dict has keys like ``type``, ``env``, ``us``, ``free_heap``,
                 etc. as appropriate for the record type).

    Returns:
        A structured result dict identical in schema to the one returned by
        ``parse_log``, but built solely from the ``records`` argument.
    """
    # Re-use the same internal logic by calling parse_log on a synthetic
    # text built from the records.  This avoids code duplication.
    # Build a minimal text containing just the record lines (no noise).
    lines: list[str] = []
    for rec in records:
        parts: list[str] = ["RP_PERF", rec["type"]]
        # Emit known keys in a reasonable order
        for key in ("env", "free_heap", "min_free_heap", "stack_main", "reset_reason",
                     "idx", "kind", "rms", "score", "decision", "us", "app_bytes", "free_bytes",
                     "blocks", "mean_us", "p95_us", "max_us"):
            if key in rec:
                val = rec[key]
                if isinstance(val, float):
                    parts.append(f"{key}={val}")
                elif isinstance(val, int):
                    parts.append(f"{key}={val}")
                else:
                    # String-valued key (e.g. env=ml)
                    parts.append(f"{key}={val}")
        lines.append(" ".join(parts))
    synthetic = "\n".join(lines)
    return parse_log(synthetic)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse RP_PERF device metric logs")
    parser.add_argument("log_path", nargs="?", default=None,
                        help="Path to log file, or '-' for stdin")
    parser.add_argument("--out", default="results/device_metrics.json",
                        help="Output JSON file path (default: results/device_metrics.json)")
    parser.add_argument("--stdout", action="store_true",
                        help="Print JSON to stdout instead of writing to --out file")
    parser.add_argument("--strict", action="store_true",
                        help="Exit with code 2 when status is PENDING")
    args = parser.parse_args(argv)

    # Read input text
    if args.log_path is not None and args.log_path != "-":
        try:
            text = Path(args.log_path).read_text(encoding="utf-8")
        except FileNotFoundError:
            text = ""
    else:
        text = sys.stdin.read()

    result = parse_log(text)

    # Output JSON
    json_text = json.dumps(result, indent=2)

    if args.stdout:
        print(json_text)
    else:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json_text + "\n", encoding="utf-8")

    # Strict mode: exit 2 if PENDING
    if args.strict and result.get("status") == "PENDING":
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(_cli_main())