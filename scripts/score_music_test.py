#!/usr/bin/env python3
"""Score the music false-alarm test (protocol: docs/music-test-protocol.md).

Inputs per detector: a timestamped serial log from ``log_serial_timed.py`` and
the playback schedule the browser recorded. A 3-of-4 vote decision counts for
a segment only if its whole 4.16 s window lies inside that segment; a single
block counts if its whole 1.04 s lies inside.

Usage:
    python scripts/score_music_test.py --log ml=results/raw/music_ml.log \\
        --log dsp=results/raw/music_dsp.log \\
        --schedule ml=results/raw/music_ml_schedule.json \\
        --schedule dsp=results/raw/music_dsp_schedule.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

WINDOW_S = 4 * 1.04
BLOCK_S = 1.04
CONF = 0.75


def parse_log(path: Path) -> tuple[list[tuple[float, bool]], list[tuple[float, bool]]]:
    """(vote decisions, single-block siren votes), each as (pc_time, is_siren)."""
    votes, blocks = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stamp, _, text = line.partition(" ")
        try:
            t = float(stamp)
        except ValueError:
            continue
        if "SIREN DETECTED" in text:
            votes.append((t, True))
        elif "Background Noise" in text:
            votes.append((t, False))
        elif text.startswith("RP_PERF block"):
            fields = dict(re.findall(r"(\w+)=([\w.]+)", text))
            if fields.get("env") == "ml":
                siren = float(fields["score"]) >= CONF
            else:
                siren = fields["decision"] == "1"
            blocks.append((t, siren))
    return votes, blocks


def assign(events, schedule, span: float) -> dict:
    """Count events whose span ends inside a segment and starts after it began."""
    counts = defaultdict(lambda: [0, 0])
    for t, siren in events:
        for seg in schedule:
            if seg["start"] + span <= t <= seg["end"] + 0.5:
                key = (seg["genre"], seg["title"], seg["speed"])
                counts[key][0] += siren
                counts[key][1] += 1
                break
    return counts


def score(logs: dict[str, Path], schedules: dict[str, list]) -> dict:
    out = {}
    for name, path in logs.items():
        votes, blocks = parse_log(path)
        out[name] = {
            "votes": assign(votes, schedules[name], WINDOW_S),
            "blocks": assign(blocks, schedules[name], BLOCK_S),
        }
    return out


def table(result: dict, names: list[str]) -> str:
    keys = sorted({k for n in names for k in result[n]["votes"]}, key=lambda k: (k[2], k[0], k[1]))
    head = "| Speed | Genre | Song | " + " | ".join(
        f"{n.upper()} false alarms" for n in names) + " |"
    lines = [head, "|" + "---|" * (3 + len(names))]
    totals = {(n, s): [0, 0] for n in names for s in ("1x", "2x")}
    for k in keys:
        cells = []
        for n in names:
            f, total = result[n]["votes"].get(k, [0, 0])
            totals[(n, k[2])][0] += f
            totals[(n, k[2])][1] += total
            cells.append(f"{f} of {total}")
        lines.append(f"| {k[2]} | {k[0]} | {k[1][:40]} | " + " | ".join(cells) + " |")
    for s in ("1x", "2x"):
        cells = [f"**{totals[(n, s)][0]} of {totals[(n, s)][1]}**" for n in names]
        lines.append(f"| {s} | **All** | | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", action="append", required=True, help="name=path")
    parser.add_argument("--schedule", action="append", required=True, help="name=path")
    args = parser.parse_args()
    logs = {k: Path(v) for k, v in (a.split("=", 1) for a in args.log)}
    schedules = {k: json.loads(Path(v).read_text()) for k, v in
                 (a.split("=", 1) for a in args.schedule)}
    result = score(logs, schedules)
    print(table(result, list(logs)))
    for n in logs:
        b = result[n]["blocks"]
        for s in ("1x", "2x"):
            f = sum(v[0] for k, v in b.items() if k[2] == s)
            total = sum(v[1] for k, v in b.items() if k[2] == s)
            print(f"{n} {s}: single blocks called siren {f} of {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
