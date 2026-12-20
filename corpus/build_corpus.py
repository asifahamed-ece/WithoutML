#!/usr/bin/env python3
"""Build the benchmark corpus + JSONL manifest.

    python corpus/build_corpus.py \
        --raw corpus/raw --out corpus/processed \
        --manifest corpus/manifests/benchmark_v1.jsonl [--include-public]

Always builds the synthetic corpus (deterministic, offline -- see
``src/withoutml/corpus.py``). With ``--include-public``, WAVs found under
``<raw>/sci_data`` (fetch them with ``corpus/fetch_public.py
--dataset sci_data_2022 --extract``) are additionally resampled to 16 kHz
mono and turned into 3 s clips, SNR mixes and 8 s streams, split by
source, and merged into the same manifest.

Train-set leakage guard
-----------------------
RescuePulse's pinned ``datasets/manifest.csv`` is the manifest its CNN was
trained from. 730 of the 902 ``Road Noises`` files and 50 of the 932
``Emergency Vehicle Sirens`` files in this public release share an exact
filename with a row in that manifest, so scoring the CNN on them would be
scoring it on its own training data. Every such file is dropped from the
public corpus (both classes, so the comparison stays on identical audio)
and reported. The guard fails closed: if the pinned manifest is missing the
build stops and tells you to run ``scripts/fetch_upstream_assets.py``.

Classification heuristic for public files: path/name containing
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
    build_public_corpus,
    build_synthetic_corpus,
    write_manifest,
)
from withoutml.leakage import (  # noqa: E402
    load_upstream_training_names,
    split_leaked,
)

_SIREN_TOKENS = ("siren", "ambulance", "emergency")
_NOISE_TOKENS = ("road", "noise")


def _classify(path: Path) -> int | None:
    text = " ".join(p.lower() for p in path.parts)
    if any(tok in text for tok in _SIREN_TOKENS):
        return 1
    if any(tok in text for tok in _NOISE_TOKENS):
        return 0
    return None


def discover_public_wavs(raw_dir: Path) -> tuple[list[Path], list[Path]]:
    """Sorted ``(siren_paths, noise_paths)`` for classifiable WAVs under raw_dir.

    Looks for ``<raw>/sci_data_2022`` then ``<raw>/sci_data``; falls back to
    scanning ``raw_dir`` itself. Unclassifiable files are skipped with a
    warning. Leakage filtering happens in :func:`filter_leaked`.
    """
    candidates: list[Path] = []
    for base_name in ("sci_data_2022", "sci_data"):
        base = raw_dir / base_name
        if base.is_dir():
            candidates = sorted(p for p in base.rglob("*.wav") if p.is_file())
            break
    if not candidates and raw_dir.is_dir():
        candidates = sorted(raw_dir.rglob("*.wav"))

    sirens: list[Path] = []
    noises: list[Path] = []
    for p in candidates:
        label = _classify(p)
        if label is None:
            print(f"WARN: skipping unclassifiable public wav: {p}", file=sys.stderr)
            continue
        (sirens if label == 1 else noises).append(p)
    return sirens, noises


def filter_leaked(
    sirens: list[Path], noises: list[Path], manifest_path: str | Path | None = None
) -> tuple[list[Path], list[Path]]:
    """Drop every file the upstream CNN was trained on (fails closed)."""
    blocked = load_upstream_training_names(manifest_path)
    kept_s, leaked_s = split_leaked(sirens, blocked)
    kept_n, leaked_n = split_leaked(noises, blocked)
    if leaked_s or leaked_n:
        print(
            f"leakage guard: dropped {len(leaked_s)} siren + {len(leaked_n)} "
            f"noise file(s) present in the upstream CNN training manifest "
            f"({len(kept_s)} siren + {len(kept_n)} noise kept)"
        )
    return kept_s, kept_n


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
    parser.add_argument("--public-only", action="store_true",
                        help="build only the public corpus (no synthetic rows)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    records: list[dict] = []

    sirens, noises = (
        discover_public_wavs(args.raw) if args.raw.is_dir() else ([], [])
    )
    if args.include_public and (sirens or noises):
        try:
            sirens, noises = filter_leaked(sirens, noises)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(
            f"building public corpus from {len(sirens)} siren + {len(noises)} "
            f"noise recording(s) (16 kHz mono, clips + SNR mixes + streams)..."
        )
        records.extend(
            build_public_corpus(sirens, noises, args.out, seed=args.seed)
        )
    elif args.include_public:
        print(
            "WARN: --include-public requested but no public WAVs found under "
            f"{args.raw} (expected e.g. {args.raw / 'sci_data'}). "
            "Run `python corpus/fetch_public.py --dataset sci_data_2022 --extract` "
            "to download them (~2.29 GB). Building synthetic corpus instead.",
            file=sys.stderr,
        )
    elif not (sirens or noises):
        print(
            "WARN: public corpus not found under "
            f"{args.raw} (expected e.g. {args.raw / 'sci_data'}); building synthetic "
            "corpus instead. Fetch public data with "
            "`python corpus/fetch_public.py --dataset sci_data_2022 --extract` "
            "(~2.29 GB) and re-run with --include-public.",
            file=sys.stderr,
        )
    else:
        print(f"INFO: {len(sirens) + len(noises)} public WAV(s) present but "
              "--include-public not set; building synthetic corpus only.")

    if not args.public_only:
        print("building synthetic corpus...")
        records.extend(build_synthetic_corpus(args.out, seed=args.seed))
    elif not records:
        print("ERROR: --public-only produced no rows", file=sys.stderr)
        return 1

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    gitkeep = args.manifest.parent / ".gitkeep"
    if not gitkeep.exists():
        gitkeep.touch()
    write_manifest(records, args.manifest)

    n_dev = sum(1 for r in records if r["split"] == "dev")
    n_test = sum(1 for r in records if r["split"] == "test")
    n_pos = sum(1 for r in records if r["label"] == 1)
    modes: dict[str, int] = {}
    for r in records:
        modes[r["mode"]] = modes.get(r["mode"], 0) + 1
    print(f"wrote {len(records)} records ({n_pos} siren / {len(records) - n_pos} noise; "
          f"{n_dev} dev / {n_test} test; modes={modes}) -> {args.manifest}")
    print(f"processed WAVs under {args.out} (manifest paths are relative to this dir)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
