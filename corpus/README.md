# Corpus — benchmark audio for ML-vs-DSP siren detection

This directory holds corpus *tooling and provenance only*. Audio itself
(`raw/`, `processed/`) and generated manifests (`manifests/*.jsonl`) are
gitignored; `manifests/.gitkeep` keeps the directory in git.

## Public dataset (primary benchmark corpus)

| Field | Value |
|---|---|
| Title | Large-Scale Audio Dataset for Emergency Vehicle Sirens and Road Noises |
| Figshare article | [19291472](https://figshare.com/articles/dataset/Large-Scale_Audio_Dataset_for_Emergency_Vehicle_Sirens_and_Road_Noises/19291472) |
| DOI | 10.6084/m9.figshare.19291472.v2 |
| Published | 2022-03-03 |
| API | `https://api.figshare.com/v2/articles/19291472` |
| Content (API description) | ~1,800 sound files from different resources: ambulance/emergency-vehicle siren WAVs and other road-noise WAVs, plus extracted-feature CSVs |
| License | Brief for this task states CC0. The API `license` field returned empty when checked here, so re-verify the license on the landing page before redistributing audio or derived features. |

Files listed by the API (verified 2026-12-20 via the API and HEAD
requests — the download URLs redirect to figshare's object storage):

| File | Bytes | ~Size |
|---|---:|---:|
| `Ambulance_final.csv` | 447,642 | 0.4 MiB |
| `Road_final.csv` | 458,959 | 0.4 MiB |
| `Emergency Vehicle Sirens.zip` | 1,086,241,971 | 1.01 GiB |
| `Road Noises.zip` | 1,208,215,622 | 1.13 GiB |
| **Total** | **2,295,364,194** | **~2.29 GB (2.14 GiB)** |

### Download feasibility finding (Task 2)

The API and file URLs are reachable and sizes confirmed, but the full
download (~2.29 GB) was **not** performed for Task 2: it exceeds the
"< 2 min download" budget and is unnecessary to validate the pipeline,
which is required to work end-to-end on synthetic data alone. All tests
therefore use synthetic fixtures only.

```bash
# List files/sizes without downloading:
python corpus/fetch_public.py --dataset sci_data_2022 --check-only

# Download (~2.29 GB) into corpus/raw/sci_data/ and unpack the zips:
python corpus/fetch_public.py --dataset sci_data_2022 --extract

# No download at all (synthetic path):
python corpus/fetch_public.py --dataset synthetic
```

`fetch_public.py` is stdlib-only, streams downloads, skips files whose
size already matches the API listing, and guards zip extraction against
path traversal.

### Leakage guard (required before benchmarking)

RescuePulse's pinned `datasets/manifest.csv`
(`reference/UPSTREAM.md`) is **the manifest its CNN was trained from**:
`scripts/extract_features.py` reads it and `scripts/train_model.py`
trains on the features it writes. 730 of the 902 `Road Noises` files and
50 of the 932 `Emergency Vehicle Sirens` files in the public release
share an exact filename with a row of that manifest, and every overlap
agrees with its class label. Scoring the CNN on those recordings would
be scoring it on its own training data.

`src/withoutml/leakage.py` reads the pinned manifest and the public
builder drops every file whose basename appears in it — both classes,
so the comparison stays on identical audio. The guard **fails closed**:
if the pinned manifest has not been fetched the build stops and tells you
to run `scripts/fetch_upstream_assets.py`. Upstream ships no audio, only
filenames, so matching is by basename (content hashing is impossible).
The build prints how many files were dropped. After exclusion 882 siren
and 172 road-noise recordings remain (~1.66 h siren, ~0.47 h road noise).

### Public corpus layout

`build_public_corpus()` in `src/withoutml/corpus.py` mirrors the
synthetic layout so the benchmark, tuner and report run unchanged:

- **Sources:** a deterministic seeded sample capped at
  `PUBLIC_MAX_SIREN_SOURCES = 120` siren files and
  `PUBLIC_MAX_NOISE_SOURCES = 120` noise files (~2 minutes to build).
  The cap exists because dev-only tuning re-scores every dev item at
  ~2,000 grid points; it still covers every SNR bucket and both onset
  phases.
- **Per siren source:** 1 clean 3 s clip; 1 SNR-mixed 3 s clip per SNR in
  {-5, 0, 5, 10, 15} dB; 2 **8 s** streams (`PUBLIC_STREAM_S`) with the
  siren entering at 0.26 s and 0.52 s over a real road-noise bed, SNR
  cycling through the mix list. Both the siren and the bed are levelled
  to a fixed RMS before mixing so the SNR is set exactly, independent of
  recording level (real files arrive at median AC RMS 0.17 vs 0.06).
- **Per noise source:** 1 clean 3 s clip and 1 8 s
  `noise_stream` (false-alarm rate).
- **Stream length is 8 s, not 12 s:** after leakage exclusion the median
  siren recording is 7.2 s and only 56 files reach 12 s. 8 s is still
  7.7× the ML block and ~2× its 4.16 s vote window. Sirens are taken from
  sample 0 of their file (measured median leading silence 0.00 s), so the
  annotated onset is the real one. If the recording is shorter than the
  post-onset window it is **looped with a 10 ms crossfaded seam** (not
  zero-padded): padding would make the measured SNR higher than declared
  and leave the CNN's vote window looking at silence, while a hard loop
  seam would click. The crossfade keeps the loop click-free and the SNR
  exact.
- **Leakage safety:** the dev/test split is per `source_id`; every mixing
  bed is drawn from noise sources in the **same split** as the siren, so
  no waveform (siren or bed) crosses the boundary.
- **Provenance fields:** `siren_type` / `noise_type` are `"public"` (so
  `detect_provenance()` reports `public`, or `mixed` if synthetic rows
  are merged in).

## Synthetic corpus (offline / CI path)

Implemented in `src/withoutml/corpus.py`
(`build_synthetic_corpus(out_dir, seed=42)`). It generates:

- **Sources** (unique `source_id` per base clip): 3 sirens per kind
  (`wail` 600–1500 Hz slow sweep, `yelp` 700–1700 Hz fast sweep,
  `hi_lo` 700/1200 Hz alternating; sine + 2 harmonics at 0.5/0.25
  amplitude, gentle AM) and 3 noises per kind (`white`/`pink`/`brown`).
- **Per siren source:** 1 clean 3 s clip; 5 SNR-mixed 3 s clips at
  SNR ∈ {-5, 0, 5, 10, 15} dB (noise scaled to measured SNR, fresh noise
  per item); 5 twelve-second streams with siren onsets at
  {0.0, 0.26, 0.52, 0.78, 1.04} s and SNR cycling through the mix list
  (noise level continuous across the onset).
- **Per noise source:** 1 clean 3 s clip and 1 twelve-second
  `noise_stream`.
- **Files:** 16 kHz mono PCM16 WAVs under `<out>/siren/` and
  `<out>/noise/` (soundfile if available, else scipy).
- **Leakage rule:** sources are split with
  `split_sources(..., test_frac=0.3)` stratified by label; every derived
  item inherits its source's split, and no waveform (base or mixing
  noise) is reused across the dev/test boundary. A `source_id` therefore
  appears in exactly one split.
- **Determinism:** same `seed` reproduces identical WAV bytes, hence
  identical `sha256` lists.

Synthetic results are a pipeline smoke test, **not** benchmark evidence:
never report synthetic-corpus numbers as ML-vs-DSP results. The public
corpus above remains the primary benchmark source.

## Building

```bash
# Synthetic only (works with no download; prints a WARN about the missing
# public corpus):
python corpus/build_corpus.py \
    --raw corpus/raw --out corpus/processed \
    --manifest corpus/manifests/benchmark_v1.jsonl

# Additionally process public WAVs found under corpus/raw/sci_data
# (fetch + --extract first, see above). Files are classified by
# path/name: siren|ambulance|emergency -> label 1; road|noise -> label 0;
# others are skipped with a WARN. Every file the upstream CNN was trained
# on is dropped (see the leakage guard above), then the remainder becomes
# 3 s clips, SNR mixes and 8 s streams, split by source.
python corpus/build_corpus.py --include-public

# Public rows only (no synthetic rows) — the provenance the report calls
# "public":
python corpus/build_corpus.py --include-public --public-only
```

If `--include-public` is given but no public WAVs are present, the build
prints a WARN naming the expected location and still builds the
synthetic corpus — exit code stays 0.

## Manifest format

One JSON object per line (`write_manifest(records, path)`). Every record:

| Field | Type | Meaning |
|---|---|---|
| `item_id` | string | unique, deterministic item id |
| `path` | string | WAV path **relative to the `--out` directory** (`<out>/<path>`) |
| `label` | 0/1 | 1 = siren present, 0 = noise only |
| `split` | `dev`/`test` | inherited from the item's source |
| `mode` | `clip`/`stream`/`noise_stream` | 3 s clip / siren-in-noise stream / noise-only stream |
| `snr_db` | float or null | mixing SNR; null for clean items |
| `siren_type` | string or null | `wail`/`yelp`/`hi_lo`/`public`; null for noise items |
| `noise_type` | string or null | `white`/`pink`/`brown`/`public`; null for clean siren clips |
| `onset_s` | float | siren onset within the item (0.0 for clips/noise) |
| `duration_s` | float | 3.0 for clips; 12.0 for synthetic streams, 8.0 for public streams |
| `source_id` | string | base clip this item was derived from |
| `sha256` | string | hex sha256 of the WAV file bytes |

## Tests

```bash
PYTHONPATH=src python -m pytest tests/test_corpus_build.py -q
```

Offline, fast, `tmp_path`-based: SNR accuracy (±1 dB), synthetic-siren
dominant-frequency behavior, stratified/disjoint splitting, manifest
round-trip, no `source_id` crossing the split, and seed determinism.
