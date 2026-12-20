"""Benchmark runner: evaluate a detector over a manifest split.

Public API
----------
``ItemResult``
    One evaluated manifest item.
``run_benchmark(...)``
    Run a detector over one split and write a CSV of per-item results.
``summarise(...)``
    Aggregate a results CSV into plain-python metric dictionaries.

Detection contract
------------------
A *detector* is any object exposing::

    process_stream(pcm: np.ndarray, sr: int = 16000) -> DetectionTrace

where ``DetectionTrace`` has ``times_s``, ``scores`` and ``decisions``
arrays of equal length. ``times_s`` are *end* times of each block/frame,
so ``decisions[i]`` is the decision that becomes available at
``times_s[i]``. ``DetectionTrace`` is duck-typed: the ML and DSP traces
are distinct classes with the same field names.

Item-level decision rules
-------------------------
``clip`` / ``stream``
    ``detected = any(decisions)``; ``score = max(scores)``.
``stream`` additionally reports
    ``latency_s = first_decision_time - onset_s``. A negative value means
    the detector fired *before* the annotated onset (a pre-onset false
    trigger); it is reported as-is rather than clipped, because hiding it
    would flatter the detector.
``noise_stream``
    ``detected = any(decisions)`` is a false alarm; ``label`` is 0, so
    ``pred == 1`` marks the false alarm. Latency is not meaningful.

Path resolution
---------------
Manifest ``path`` values written by :mod:`withoutml.corpus` are relative
to the corpus output directory, which is the *parent of the manifest's
directory* (``corpus/processed`` for ``corpus/manifests/x.jsonl``).
``run_benchmark`` resolves in this order: absolute path, ``audio_root``
(if given), ``<manifest-dir>/../processed/`` (the canonical layout),
manifest-dir parent, manifest dir, current directory. The first existing
candidate wins; if none exist the error names every candidate tried.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from withoutml.corpus import resample_mono_16k
from withoutml.metrics import binary_metrics, false_alarms_per_hour, latency_stats

__all__ = [
    "ItemResult",
    "CSV_COLUMNS",
    "load_manifest",
    "resolve_audio_path",
    "load_audio",
    "run_benchmark",
    "summarise",
]

CSV_COLUMNS = [
    "item_id",
    "detector",
    "split",
    "mode",
    "label",
    "pred",
    "score",
    "detected",
    "latency_s",
    "snr_db",
    "siren_type",
    "noise_type",
    "operating_point",
]

TARGET_SR = 16000
VALID_MODES = ("clip", "stream", "noise_stream")
VALID_SPLITS = ("dev", "test")


@dataclass
class ItemResult:
    """One evaluated manifest item."""

    item_id: str
    detector: str
    split: str
    mode: str
    label: int
    pred: int
    score: float
    detected: bool
    latency_s: float | None
    snr_db: float | None
    siren_type: str
    noise_type: str
    source_id: str
    operating_point: str

    def as_row(self) -> list[Any]:
        """Values in :data:`CSV_COLUMNS` order, CSV-ready."""
        return [
            self.item_id,
            self.detector,
            self.split,
            self.mode,
            self.label,
            self.pred,
            repr(self.score),
            "True" if self.detected else "False",
            "" if self.latency_s is None else repr(self.latency_s),
            "" if self.snr_db is None else repr(self.snr_db),
            self.siren_type,
            self.noise_type,
            self.operating_point,
        ]


# ---------------------------------------------------------------------------
# Manifest + audio loading
# ---------------------------------------------------------------------------


def load_manifest(manifest_path: str | Path) -> list[dict]:
    """Read a JSONL manifest into a list of dicts (blank lines skipped)."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"manifest not found: {path} "
            "(build it with corpus/build_corpus.py)"
        )
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return records


def resolve_audio_path(
    record: dict,
    manifest_path: str | Path,
    audio_root: str | Path | None = None,
) -> Path:
    """Resolve a manifest ``path`` to an existing audio file.

    See the module docstring for the search order. Raises
    ``FileNotFoundError`` listing every candidate when none exist.
    """
    raw = str(record["path"])
    manifest_dir = Path(manifest_path).resolve().parent

    if Path(raw).is_absolute():
        candidates = [Path(raw)]
    else:
        candidates = []
        if audio_root is not None:
            candidates.append(Path(audio_root) / raw)
        # Corpus layout: <corpus>/manifests/<manifest>.jsonl with audio
        # written under <corpus>/processed/, so try that first.
        candidates.append(manifest_dir.parent / "processed" / raw)
        candidates.append(manifest_dir.parent / raw)
        candidates.append(manifest_dir / raw)
        candidates.append(Path.cwd() / raw)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"audio for item {record.get('item_id')!r} not found; tried: {tried}"
    )


def load_audio(path: str | Path, sr: int = TARGET_SR) -> np.ndarray:
    """Load an audio file as mono float32 at ``sr``, scaled to [-1, 1]."""
    path = Path(path)
    try:
        import soundfile as sf

        data, file_sr = sf.read(str(path), always_2d=False)
    except Exception as exc:  # noqa: BLE001 - fall back to scipy
        try:
            from scipy.io import wavfile

            file_sr, data = wavfile.read(str(path))
        except Exception as exc2:  # noqa: BLE001
            raise RuntimeError(f"cannot decode {path}: {exc2}") from exc2

    data = np.asarray(data)
    if data.ndim > 1:
        # (frames, channels) or (channels, frames) -> mono
        axis = 0 if data.shape[0] < data.shape[1] else 1
        data = data.mean(axis=axis)

    if data.dtype.kind in "iu":
        info = np.iinfo(data.dtype)
        scale = max(abs(int(info.min)), int(info.max))
        data = data.astype(np.float64) / float(scale) if scale else data.astype(np.float64)
    else:
        data = data.astype(np.float64, copy=False)

    if int(file_sr) != int(sr):
        data = resample_mono_16k(data, int(file_sr))

    return np.ascontiguousarray(data, dtype=np.float32)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _evaluate_item(
    *,
    record: dict,
    detector: Any,
    detector_name: str,
    split: str,
    operating_point: str,
    manifest_path: Path,
    audio_root: Path | None,
) -> ItemResult:
    item_id = str(record["item_id"])
    mode = str(record["mode"])
    if mode not in VALID_MODES:
        raise ValueError(f"item {item_id!r}: unknown mode {mode!r}")
    if "label" not in record:
        raise ValueError(f"item {item_id!r}: manifest row has no 'label'")

    label = int(record["label"])
    snr_db = record.get("snr_db")
    onset_s = record.get("onset_s")

    audio_path = resolve_audio_path(record, manifest_path, audio_root)
    try:
        pcm = load_audio(audio_path)
    except Exception as exc:  # noqa: BLE001 - re-raise with item context
        raise RuntimeError(
            f"failed to load audio for item {item_id!r} at {audio_path}: {exc}"
        ) from exc

    common = dict(
        item_id=item_id,
        detector=detector_name,
        split=split,
        mode=mode,
        label=label,
        snr_db=None if snr_db is None else float(snr_db),
        siren_type=str(record.get("siren_type") or ""),
        noise_type=str(record.get("noise_type") or ""),
        source_id=str(record.get("source_id") or ""),
        operating_point=operating_point,
    )

    # Too short for even one frame: no decision is possible.
    if pcm.size == 0:
        return ItemResult(pred=0, score=0.0, detected=False, latency_s=None, **common)

    trace = detector.process_stream(pcm, sr=TARGET_SR)
    if operating_point == "raw":
        # Raw per-block operating point: skip the temporal debounce and use
        # the detector's per-block classification. Only detectors that expose
        # ``raw_decisions`` (the ML CNN) support it; for the DSP path the
        # per-frame decision already is the raw one.
        raw = getattr(trace, "raw_decisions", None)
        decisions = np.asarray(
            trace.decisions if raw is None else raw, dtype=bool
        ).ravel()
    else:
        decisions = np.asarray(trace.decisions, dtype=bool).ravel()
    scores = np.asarray(trace.scores, dtype=float).ravel()
    times = np.asarray(trace.times_s, dtype=float).ravel()
    if not (len(decisions) == len(scores) == len(times)):
        raise RuntimeError(
            f"detector {detector_name!r} returned ragged trace for {item_id!r}: "
            f"times={len(times)} scores={len(scores)} decisions={len(decisions)}"
        )

    if decisions.size == 0:
        return ItemResult(pred=0, score=0.0, detected=False, latency_s=None, **common)

    detected = bool(decisions.any())
    score = float(scores.max()) if scores.size else 0.0
    latency_s: float | None = None
    if mode == "stream" and detected:
        first = float(times[int(np.argmax(decisions))])
        latency_s = first - float(onset_s if onset_s is not None else 0.0)

    return ItemResult(
        pred=int(detected),
        score=score,
        detected=detected,
        latency_s=latency_s,
        **common,
    )


def run_benchmark(
    detector: Any,
    manifest_path: str | Path,
    split: str,
    out_dir: str | Path,
    detector_name: str,
    operating_point: str = "default",
    audio_root: str | Path | None = None,
) -> Path:
    """Evaluate ``detector`` on the ``split`` rows of a manifest.

    Writes ``<out_dir>/<detector_name>_<split>_<operating_point>.csv`` with
    the columns in :data:`CSV_COLUMNS`, sorted by ``(mode, item_id)``, and
    returns that path.
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")

    manifest_path = Path(manifest_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [r for r in load_manifest(manifest_path) if r.get("split") == split]
    if not records:
        raise ValueError(
            f"manifest {manifest_path} has no rows with split={split!r}"
        )

    results = [
        _evaluate_item(
            record=record,
            detector=detector,
            detector_name=detector_name,
            split=split,
            operating_point=operating_point,
            manifest_path=manifest_path,
            audio_root=None if audio_root is None else Path(audio_root),
        )
        for record in records
    ]
    results.sort(key=lambda r: (r.mode, r.item_id))

    csv_path = out_dir / f"{detector_name}_{split}_{operating_point}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        for result in results:
            writer.writerow(result.as_row())
    return csv_path


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


def _read_results(csv_path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "item_id": raw["item_id"],
                    "mode": raw["mode"],
                    "label": int(raw["label"]),
                    "pred": int(raw["pred"]),
                    "score": float(raw["score"]) if raw["score"] else 0.0,
                    "detected": raw["detected"].strip().lower() == "true",
                    "latency_s": float(raw["latency_s"]) if raw["latency_s"] else None,
                    "snr_db": float(raw["snr_db"]) if raw["snr_db"] else None,
                    "siren_type": raw["siren_type"],
                    "noise_type": raw["noise_type"],
                }
            )
    return rows


def _metrics_for(rows: list[dict]) -> dict[str, float]:
    return binary_metrics(
        [r["label"] for r in rows], [r["pred"] for r in rows]
    )


def _group_metrics(rows: list[dict], key_fn) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(key_fn(row), []).append(row)
    return {name: _metrics_for(group) for name, group in sorted(groups.items())}


def _plain(obj: Any) -> Any:
    """Recursively convert numpy scalars to plain python; NaN/inf -> None."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if np.isfinite(value) else None
    return obj


def summarise(
    csv_path: str | Path,
    manifest_path: str | Path | None = None,
) -> dict:
    """Aggregate a results CSV into plain-python metrics.

    ``overall`` covers ``clip`` + ``stream`` rows only. ``noise_stream``
    rows are pure-noise recordings used for the false-alarm rate; folding
    them into precision/recall would mix "did it fire on a siren" with
    "did it fire on nothing", so they are reported separately through
    ``false_alarms_per_hour`` and ``by_mode["noise_stream"]``.

    ``false_alarms_per_hour`` needs the noise-only audio duration, which
    is read from ``manifest_path`` (``duration_s``). Without a manifest
    both ``false_alarms_per_hour`` and ``noise_hours`` are ``None``
    rather than a fabricated zero.
    """
    csv_path = Path(csv_path)
    rows = _read_results(csv_path)

    detection_rows = [r for r in rows if r["mode"] in ("clip", "stream")]
    noise_rows = [r for r in rows if r["mode"] == "noise_stream"]
    clip_rows = [r for r in rows if r["mode"] == "clip"]
    stream_rows = [r for r in rows if r["mode"] == "stream"]

    by_mode = {
        mode: _metrics_for([r for r in rows if r["mode"] == mode])
        for mode in VALID_MODES
        if any(r["mode"] == mode for r in rows)
    }

    by_snr = _group_metrics(
        clip_rows, lambda r: "clean" if r["snr_db"] is None else f"{r['snr_db']:g}"
    )
    # Siren-type recall is only meaningful over positive rows: a noise clip
    # has no siren type, and including it would add an "unknown" bucket whose
    # recall is 0 by construction.
    by_siren_type = _group_metrics(
        [r for r in detection_rows if r["label"] == 1],
        lambda r: r["siren_type"] or "unknown",
    )
    by_noise_type = _group_metrics(noise_rows, lambda r: r["noise_type"] or "unknown")

    noise_hours: float | None = None
    fa_per_hour: float | None = None
    n_false_alarms = sum(1 for r in noise_rows if r["detected"])

    resolved_manifest = (
        Path(manifest_path) if manifest_path is not None else _find_manifest(csv_path)
    )
    if resolved_manifest is not None and noise_rows:
        try:
            durations = {
                str(rec["item_id"]): float(rec.get("duration_s") or 0.0)
                for rec in load_manifest(resolved_manifest)
            }
        except (FileNotFoundError, ValueError):
            durations = {}
        total_s = sum(
            durations.get(r["item_id"], 0.0) for r in noise_rows
        )
        if total_s > 0.0:
            noise_hours = total_s / 3600.0
            fa_per_hour = false_alarms_per_hour(n_false_alarms, noise_hours)

    latencies = [r["latency_s"] for r in stream_rows if r["latency_s"] is not None]

    return _plain(
        {
            "n_items": len(rows),
            "overall": _metrics_for(detection_rows) if detection_rows else None,
            "by_mode": by_mode,
            "by_snr": by_snr,
            "by_siren_type": by_siren_type,
            "by_noise_type": by_noise_type,
            "n_false_alarms": n_false_alarms,
            "noise_hours": noise_hours,
            "false_alarms_per_hour": fa_per_hour,
            "latency": latency_stats(latencies),
        }
    )


def _find_manifest(csv_path: Path) -> Path | None:
    """Best-effort lookup of the manifest a CSV was produced from."""
    for parent in [csv_path.parent, *csv_path.parent.parents]:
        candidate = parent / "manifests" / "benchmark_v1.jsonl"
        if candidate.is_file():
            return candidate
    return None
