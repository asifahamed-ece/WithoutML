#!/usr/bin/env python3
"""Fetch the primary public corpus (figshare article 19291472) -- or not.

Dataset: "Large-Scale Audio Dataset for Emergency Vehicle Sirens and
Road Noises", DOI 10.6084/m9.figshare.19291472.v2, published 2022-03-03.
The figshare API (https://api.figshare.com/v2/articles/19291472) lists
four files: two feature CSVs plus ``Emergency Vehicle Sirens.zip``
(~1.09 GB) and ``Road Noises.zip`` (~1.21 GB) -- about 2.29 GB total.
Always re-check sizes/license on the landing page before redistributing.

Usage:
    python corpus/fetch_public.py --dataset sci_data_2022 [--extract]
    python corpus/fetch_public.py --dataset sci_data_2022 --check-only
    python corpus/fetch_public.py --dataset synthetic   # no download

``--check-only`` lists the files and total size without downloading.
Downloads go to ``corpus/raw/sci_data/`` (gitignored); already-downloaded
files whose size matches the API listing are skipped. ``--extract``
unpacks the zips under ``corpus/raw/sci_data/<zip-stem>/`` with a
path-traversal guard. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTICLE_ID = 19291472
ARTICLE_API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"
DEFAULT_OUT = REPO_ROOT / "corpus" / "raw" / "sci_data"


def list_article_files(article_id: int = ARTICLE_ID) -> list[dict]:
    req = urllib.request.Request(
        f"https://api.figshare.com/v2/articles/{article_id}",
        headers={"Accept": "application/json", "User-Agent": "WithoutML-corpus-fetch/1.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    files = payload.get("files") or []
    if not files:
        raise RuntimeError(f"figshare article {article_id}: no files listed in API response")
    return files


def _fmt_size(n: int) -> str:
    if n >= 1024**3:
        return f"{n / 1024**3:.2f} GiB"
    if n >= 1024**2:
        return f"{n / 1024**2:.1f} MiB"
    return f"{n} B"


def download_file(url: str, dest: Path, expected_size: int | None, *, force: bool = False) -> None:
    if dest.exists() and not force:
        if expected_size is None or dest.stat().st_size == expected_size:
            print(f"skip (already downloaded, size OK): {dest}")
            return
        print(f"re-download (size mismatch): {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "WithoutML-corpus-fetch/1.0"})
    done = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if expected_size:
                pct = 100.0 * done / expected_size
                print(f"\r  {dest.name}: {_fmt_size(done)} / {_fmt_size(expected_size)} ({pct:.0f}%)", end="", flush=True)
    print()
    if expected_size is not None and tmp.stat().st_size != expected_size:
        raise RuntimeError(
            f"size mismatch for {dest.name}: got {tmp.stat().st_size}, expected {expected_size}"
        )
    tmp.replace(dest)
    print(f"downloaded: {dest} ({_fmt_size(dest.stat().st_size)})")


def extract_zip(zip_path: Path, extract_root: Path) -> int:
    dest_root = extract_root / zip_path.stem
    dest_root.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            target = (dest_root / member.filename).resolve()
            if not str(target).startswith(str(dest_root.resolve())):
                raise RuntimeError(f"unsafe zip member path: {member.filename!r}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            n_written += 1
    print(f"extracted {n_written} files from {zip_path.name} -> {dest_root}")
    return n_written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True,
                        choices=["sci_data_2022", "synthetic"],
                        help="sci_data_2022 = figshare article 19291472; synthetic = no download")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"download directory (default: {DEFAULT_OUT})")
    parser.add_argument("--article-id", type=int, default=ARTICLE_ID)
    parser.add_argument("--check-only", action="store_true",
                        help="list files/sizes from the figshare API and exit (no download)")
    parser.add_argument("--extract", action="store_true",
                        help="unpack downloaded zips under <out>/<zip-stem>/")
    parser.add_argument("--force", action="store_true",
                        help="re-download even if a correctly-sized file exists")
    args = parser.parse_args(argv)

    if args.dataset == "synthetic":
        print("dataset=synthetic: no download. build_synthetic_corpus() generates data locally; "
              "see corpus/build_corpus.py.")
        return 0

    try:
        files = list_article_files(args.article_id)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"ERROR: could not query figshare API ({ARTICLE_API_URL}): {exc}", file=sys.stderr)
        return 1

    total = 0
    print(f"figshare article {args.article_id} ({ARTICLE_API_URL}):")
    for f in files:
        size = int(f.get("size") or 0)
        total += size
        print(f"  {f.get('name')}: {size} bytes ({_fmt_size(size)})  id={f.get('id')}")
    print(f"total: {total} bytes ({_fmt_size(total)})")

    if args.check_only:
        print("check-only: nothing downloaded.")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    downloaded_zips: list[Path] = []
    for f in files:
        name = Path(str(f.get("name") or f"file_{f.get('id')}")).name
        dest = args.out / name
        download_file(str(f["download_url"]), dest,
                      int(f["size"]) if f.get("size") else None, force=args.force)
        if dest.suffix.lower() == ".zip":
            downloaded_zips.append(dest)

    if args.extract:
        for zp in downloaded_zips:
            extract_zip(zp, args.out)
    else:
        print("note: pass --extract to unpack the zips into per-zip directories.")
    print(f"done. files under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
