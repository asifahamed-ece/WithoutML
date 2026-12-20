#!/usr/bin/env python3
"""Build the benchmark corpus + JSONL manifest.

    python corpus/build_corpus.py \
        --raw corpus/raw --out corpus/processed \
        --manifest corpus/manifests/benchmark_v1.jsonl [--include-public]

Always builds the synthetic corpus (deterministic, offline -- see
``src/withoutml/corpus.py``). With ``--include-public``, WAVs found under
``<raw>/sci_data`` (fetch them with ``corpus/fetch_public.py
--dataset sci_data_2022 --extract``) are additionally resampled to 16 kHz
mono, written as 3 s clips, split by source, and merged into the same
manifest. Classification heuristic for public files: path/name containing
"siren"/"ambulance"/"emergency" -> label 1; "road"/"noise" -> label 0;
anything else is skipped with a warning.

If public data is requested (or expected by a default run) but absent,
this prints a clear WARN and still builds the synthetic corpus, so the
pipeline works end-to-end with no download. Manifest ``path`` fields are
relative to ``--out``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(REPO_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from withoutml.corpus import (  # noqa: E402
    SR,
    build_synthetic_corpus,
    resample_mono_16k,
    split_sources,
    write_manifest,
    write_pcm16_wav,
)

_SIREN_TOKENS = ("siren", "ambulance", "emergency")
_NOISE_TOKENS = ("road", "noise")


def _read_audio(path: Path):
    """Return (audio_float_mono_or_multi, sr) via soundfile, else scipy."""
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), always_2d=False)
        return data, int(sr)
    except ImportError:
        from scipy.io import wavfile

        sr, data = wavfile.read(str(path))
        return data, int(sr)


def _classify(path: Path) -> int | None:
    text = " ".join(p.lower() for p in path.parts)
    if any(tok in text for tok in _SIREN_TOKENS):
        return 1
    if any(tok in text for tok in _NOISE_TOKENS):
        return 0
    return None


def discover_public_wavs(raw_dir: Path) -> list[tuple[Path, int]]:
    """Sorted [(path, label)] for classifiable WAVs under <raw>/sci_data* (or raw)."""
    candidates: list[Path] = []
    for base_name in ("sci_data_2022", "sci_data"):
        base = raw_dir / base_name
        if base.is_dir():
            candidates = sorted(p for p in base.rglob("*.wav") if p.is_file())
            break
    if not candidates and raw_dir.is_dir():
        candidates = sorted(raw_dir.rglob("*.wav"))
    out: list[tuple[Path, int]] = []
    for p in candidates:
        label = _classify(p)
        if label is None:
            print(f"WARN: skipping unclassifiable public wav: {p}", file=sys.stderr)
            continue
        out.append((p, label))
    return out


def build_public_corpus(raw_dir: Path, out_dir: Path, seed: int = 42) -> list[dict]:
    """Resample public WAVs to 16 kHz mono 3 s clips under out_dir; return records."""
    found = discover_public_wavs(raw_dir)
    if not found:
        return []

    source_ids: list[str] = []
    labels: dict[str, int] = {}
    usable: list[tuple[str, Path, int]] = []
    for i, (path, label) in enumerate(found):
        source_id = f"public_{i:05d}_{path.stem.lower().replace(' ', '_')}"
        source_ids.append(source_id)
        labels[source_id] = label
        usable.append((source_id, path, label))

    dev_ids, test_ids = split_sources(source_ids, labels, seed=int(seed), test_frac=0.3)
    split_of = {sid: "dev" for sid in dev_ids}
    split_of.update({sid: "test" for sid in test_ids})

    records: list[dict] = []
    skipped = 0
    for source_id, path, label in usable:
        try:
            audio, sr = _read_audio(path)
        except Exception as exc:  # unreadable file: warn and continue
            print(f"WARN: could not read {path}: {exc}", file=sys.stderr)
            skipped += 1
            continue
        x = resample_mono_16k(audio, sr)
        n_clip = 3 * SR
        if x.size < n_clip:
            print(f"WARN: skipping {path}: only {x.size / SR:.2f}s after resample (< 3s clip)", file=sys.stderr)
            skipped += 1
            continue
        clip = x[:n_clip]
        subdir = "siren" if label == 1 else "noise"
        item_id = f"{source_id}__clip"
        rel_path = f"{subdir}/{item_id}.wav"
        sha = write_pcm16_wav(out_dir / rel_path, clip, SR)
        records.append({
            "item_id": item_id,
            "path": rel_path,
            "label": int(label),
            "split": split_of[source_id],
            "mode": "clip",
            "snr_db": None,
            "siren_type": "public" if label == 1 else None,
            "noise_type": "public" if label == 0 else None,
            "onset_s": 0.0,
            "duration_s": 3.0,
            "source_id": source_id,
            "sha256": sha,
        })
    if skipped:
        print(f"WARN: skipped {skipped} public file(s); built {len(records)} public clips.", file=sys.stderr)
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=REPO_ROOT / "corpus" / "raw",
                        help="raw data root (public data expected under <raw>/sci_data)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "corpus" / "processed",
                        help="processed WAV output root")
    parser.add_argument("--manifest", type=Path,
                        default=REPO_ROOT / "corpus" / "manifests" / "benchmark_v1.jsonl",
                        help="output JSONL manifest path")
    parser.add_argument("--include-public", action="store_true",
                        help="also process public WAVs under <raw>/sci_data if present")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    records: list[dict] = []

    public_paths = discover_public_wavs(args.raw) if args.raw.is_dir() else []
    if args.include_public and public_paths:
        print(f"found {len(public_paths)} public WAV(s) under {args.raw}; processing (16kHz mono, 3s clips)...")
        records.extend(build_public_corpus(args.raw, args.out, seed=args.seed))
    elif args.include_public and not public_paths:
        print(
            "WARN: --include-public requested but no public WAVs found under "
            f"{args.raw} (expected e.g. {args.raw / 'sci_data'}). "
            "Run `python corpus/fetch_public.py --dataset sci_data_2022 --extract` "
            "to download them (~2.29 GB). Building synthetic corpus instead.",
            file=sys.stderr,
        )
    elif not public_paths:
        print(
            "WARN: public corpus not found under "
            f"{args.raw} (expected e.g. {args.raw / 'sci_data'}); building synthetic "
            "corpus instead. Fetch public data with "
            "`python corpus/fetch_public.py --dataset sci_data_2022 --extract` "
            "(~2.29 GB) and re-run with --include-public.",
            file=sys.stderr,
        )
    else:
        print(f"INFO: {len(public_paths)} public WAV(s) present but --include-public not set; "
              "building synthetic corpus only.")

    print("building synthetic corpus...")
    records.extend(build_synthetic_corpus(args.out, seed=args.seed))

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    gitkeep = args.manifest.parent / ".gitkeep"
    if not gitkeep.exists():
        gitkeep.touch()
    write_manifest(records, args.manifest)

    n_dev = sum(1 for r in records if r["split"] == "dev")
    n_test = sum(1 for r in records if r["split"] == "test")
    n_pos = sum(1 for r in records if r["label"] == 1)
    print(f"wrote {len(records)} records ({n_pos} siren / {len(records) - n_pos} noise; "
          f"{n_dev} dev / {n_test} test) -> {args.manifest}")
    print(f"processed WAVs under {args.out} (manifest paths are relative to this dir)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
