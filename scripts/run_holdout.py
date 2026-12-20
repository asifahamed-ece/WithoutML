#!/usr/bin/env python3
"""Final ML vs DSP comparison on held-out recordings (see withoutml.holdout).

Sources are listed in ``corpus/holdout_v2_sources.csv`` (FSD50K and
UrbanSound8K, by Freesound ID) plus HornBase. None was used to train the CNN
or to tune the DSP detector. Primary condition: level 0.1 RMS, all siren SNRs
pooled; the other levels show how sensitive each detector is to loudness.

Usage:
    PYTHONPATH=src python scripts/run_holdout.py
    PYTHONPATH=src python scripts/run_holdout.py --smoke   # random noise only
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from withoutml import holdout as h  # noqa: E402
from withoutml.corpus import resample_mono_16k  # noqa: E402
from withoutml.dsp_detector import DspConfig  # noqa: E402

SOURCES = REPO_ROOT / "corpus" / "holdout_v2_sources.csv"
AUDIO = REPO_ROOT / "corpus" / "raw" / "holdout_v2" / "audio"
HORNBASE = REPO_ROOT / "corpus" / "raw" / "hornbase" / "Dataset"
RAW_OUT = REPO_ROOT / "results" / "raw" / "holdout_v2.csv"
TABLE_OUT = REPO_ROOT / "results" / "tables" / "holdout_v2.md"

LEVELS = (0.05, 0.1, 0.2)
PRIMARY_LEVEL = 0.1
SNRS_DB = (20.0, 10.0, 0.0)
HORN_SNR_DB = 10.0
SEED = 20261220
DETECTORS = ("ml", "dsp-vote", "ml-raw", "dsp")

_ML = None
_CFG = None


def _load(path: Path) -> np.ndarray:
    audio, sr = sf.read(path)
    return np.asarray(resample_mono_16k(audio, sr), dtype=np.float64)[: h.STREAM_N]


def real_sources() -> tuple[list[dict], list[dict]]:
    """(recordings, hornbase groups); audio is loaded lazily by path."""
    with open(SOURCES, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["load"] = AUDIO / row["dataset"].lower() / row["file"]
    horns = []
    for scenario in range(1, 11):
        for position in "ASB":
            for phone in "CJ":
                stem = f"{phone}_{scenario}_{position}"
                horns.append({
                    "id": stem,
                    "group": f"hornbase_{scenario}",
                    "horns": [HORNBASE / f"{stem}_{kind}.wav" for kind in "SLV"],
                    "bed": [HORNBASE / f"{stem}_N{i}.wav" for i in range(1, 10)],
                })
    return rows, horns


def build_stream(job: dict) -> tuple[np.ndarray, float | None]:
    rng = np.random.default_rng([SEED, job["index"]])
    if job["smoke"]:
        noise = rng.standard_normal(h.STREAM_N)
        return noise, 4.0 if job["category"] == "siren" else None
    if job["kind"] == "siren":
        return h.siren_stream(_load(job["path"]), _load(job["bed"]), job["snr"], rng)
    if job["kind"] == "hornbase":
        bed = np.concatenate([_load(p) for p in job["beds"]])
        return h.horn_stream([_load(p) for p in job["horns"]], bed, rng), None
    audio = _load(job["path"])
    if job["category"] == "horn" and audio.size < 10 * h.SR:
        bed = _load(job["bed"])
        bed *= h.rms(audio) / max(h.rms(bed), 1e-9) * 10.0 ** (-HORN_SNR_DB / 20.0)
        return h.horn_stream([audio], bed, rng), None
    return h.loop(audio, h.STREAM_N), None


def make_jobs(smoke: bool) -> list[dict]:
    if smoke:
        rows = [{"category": c, "id": f"{c}{i}", "group": f"{c}{i}", "load": None}
                for c in ("siren", "horn", "traffic") for i in range(4)]
        horns = []
    else:
        rows, horns = real_sources()
    beds = [r["load"] for r in rows if r["category"] == "traffic"]
    rng = np.random.default_rng(SEED)
    jobs: list[dict] = []
    for r in rows:
        bed = beds[int(rng.integers(len(beds)))]
        for snr in SNRS_DB if r["category"] == "siren" else (None,):
            jobs.append({
                "kind": "siren" if r["category"] == "siren" else "other",
                "category": r["category"], "id": r["id"], "group": r["group"],
                "path": r["load"], "bed": bed, "snr": snr,
            })
    for g in horns:
        jobs.append({"kind": "hornbase", "category": "hornbase", "id": g["id"],
                     "group": g["group"], "horns": g["horns"], "beds": g["bed"],
                     "snr": None})
    for index, job in enumerate(jobs):
        job.update(index=index, smoke=smoke)
    return jobs


def run_job(job: dict) -> list[dict]:
    global _ML, _CFG
    if _ML is None:
        from withoutml.ml_detector import MlDetector

        _ML = MlDetector()
        _CFG = DspConfig.from_json(REPO_ROOT / "configs" / "dsp_params.json")
    stream, onset = build_stream(job)
    rows = []
    for level in LEVELS:
        pcm = h.to_pcm(stream, level)
        dsp = h.dsp_block_decisions(pcm, _CFG)
        for name, decisions in (
            ("ml", h.ml_block_decisions(pcm, _ML)),
            ("dsp-vote", h.vote(dsp, h.loud_blocks(pcm))),
            ("ml-raw", h.ml_raw_block_decisions(pcm, _ML)),
            ("dsp", dsp),
        ):
            rows.append({
                "detector": name, "category": job["category"], "id": job["id"],
                "group": job["group"], "snr_db": job["snr"], "level": level,
                "onset_s": onset, **h.score_stream(decisions, onset),
                "blocks_on": int(np.sum(decisions)),
            })
    return rows


def _cell(values: list[bool], groups: list[str]) -> str:
    low, high = h.grouped_ci(np.array(values), np.array(groups))
    return f"{100 * np.mean(values):.0f}% ({100 * low:.0f}-{100 * high:.0f})"


def summarise(rows: list[dict]) -> str:
    def select(**want) -> list[dict]:
        return [r for r in rows if all(r[k] == v for k, v in want.items())]

    def rate(selected: list[dict], test) -> str:
        return _cell([test(r) for r in selected], [r["group"] for r in selected])

    def within(limit: float):
        return lambda r: r["delay_s"] is not None and r["delay_s"] <= limit

    out = ["# Held-out comparison v2", "",
           "Percent of streams, with 95% intervals from resampling source groups.",
           "Streams are 20.8 s; decisions are taken at 1.04 s block ends, as on the device.",
           ""]
    lines = ["| Measure (level 0.1) | n | groups | ML, vote | DSP, vote "
             "| ML, no vote | DSP, no vote |", "|---|---|---|---|---|---|---|"]
    base = {"level": PRIMARY_LEVEL}

    def add(label: str, test, **want) -> None:
        picked = [select(detector=d, **base, **want) for d in DETECTORS]
        if picked[0]:
            groups = len({r["group"] for r in picked[0]})
            cells = " | ".join(rate(p, test) for p in picked)
            lines.append(f"| {label} | {len(picked[0])} | {groups} | {cells} |")

    for limit in (2.5, 5.0, 10.0, np.inf):
        label = "at any time" if np.isinf(limit) else f"within {limit:g} s"
        add(f"Siren detected {label}", within(limit), category="siren")
    for snr in SNRS_DB:
        add(f"Siren detected within 10 s, {snr:g} dB SNR", within(10.0),
            category="siren", snr_db=snr)
    add("False alarm before the siren", lambda r: r["false_alarm"], category="siren")
    for category in sorted({r["category"] for r in rows} - {"siren"}):
        add(f"False alarm: {category}", lambda r: r["false_alarm"], category=category)
    out += lines + [""]

    out += ["| Level (RMS) | Detector | Siren within 10 s | Horn false alarm "
            "| Traffic + engine false alarm | Median delay |", "|---|---|---|---|---|---|"]
    for level in LEVELS:
        for d in DETECTORS:
            part = select(detector=d, level=level)
            sirens = [r for r in part if r["category"] == "siren"]
            horns = [r for r in part if r["category"] in ("horn", "hornbase")]
            road = [r for r in part if r["category"] in ("traffic", "engine")]
            delays = [r["delay_s"] for r in sirens if r["delay_s"] is not None]
            median = f"{np.median(delays):.1f} s" if delays else "n/a"
            out.append(f"| {level} | {d} | {rate(sirens, within(10.0))} | "
                       f"{rate(horns, lambda r: r['false_alarm'])} | "
                       f"{rate(road, lambda r: r['false_alarm'])} | {median} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true",
                        help="random noise instead of the held-out audio; writes nothing")
    args = parser.parse_args(argv)

    jobs = make_jobs(args.smoke)
    with multiprocessing.get_context("spawn").Pool() as pool:
        rows = [row for part in pool.imap(run_job, jobs, chunksize=4) for row in part]
    table = summarise(rows)
    print(table)
    if not args.smoke:
        RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
        with open(RAW_OUT, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        TABLE_OUT.write_text(table, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
