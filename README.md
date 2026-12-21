# WithoutML — ML vs non-ML siren detection on ESP32-S3

WithoutML reproduces the RescuePulse emergency-siren system with its
INT8 CNN classifier replaced by a hand-written DSP detector, then
measures both paths on identical audio. The goal is an evidence-based
answer to: *where does edge AI beat classical DSP, by how much, and
where does DSP win (latency, memory, no training data)?*

RescuePulse: <https://github.com/asifahamed-ece/RescuePulse> (pinned in
`reference/UPSTREAM.md`). This repository does not modify RescuePulse.

## Status

- **Host paths:** exact ML replica (parity rel-L2 ≈ 8e-8, class match) and
  hand-written DSP detector, tuned on dev only and frozen in
  `configs/dsp_params.json`.
- **Public corpus:** built from the Sci Data 2022 emergency-siren and
  road-noise recordings (`corpus/fetch_public.py --dataset sci_data_2022
  --extract`), resampled to 16 kHz mono, split by source recording, with
  3 s clips, SNR mixes and 8 s streams. A **leakage guard** drops every
  file listed in the upstream CNN's own training manifest
  (`datasets/manifest.csv`, pinned in `reference/UPSTREAM.md`) before
  splitting — 50 siren + 730 road-noise files — so the ML model is never
  scored on audio it was trained on.
- **Firmware:** derived PlatformIO project with a compile-time ML/DSP
  selector; both environments build clean (`pio run -e
  edgehax_esp32s3_pro_ml|_dsp -d firmware`).
- **Results:** [`docs/results.md`](docs/results.md), from a held-out test on a
  PC and speed tests on a real ESP32-S3.
- **Live test:** with the same vote, clips and volume, ML and DSP gave nearly identical
  results on the board: both caught the sirens and neither false-alarmed on Indian traffic.
- **Not done:** tests with real ambulances on a road, and power measurement.

## Measured results

Both detectors use the same 3-of-4 block vote:

| | ML (CNN) | DSP |
|---|---|---|
| Sirens detected within 10 s | 29% | **53%** |
| Median delay, when detected | 4.6 s | 4.4 s |
| Horn streams with a false alarm | **0%** | 11% |
| Traffic and engine streams with a false alarm | **0%** | 6% |
| Music votes called siren, live on the board (11 songs, 1x and 2x) | **3%** | 66% |
| Time to process 1.04 s of audio on the ESP32-S3 | 330 ms | **145 ms** |
| Load on one core at 160 MHz | 31.7% | **13.9%** |
| Static RAM, whole firmware | 283.7 KB | **209.1 KB** |
| Flash, whole firmware | 622 KB | **280 KB** |

Under equal rules DSP finds more of these sirens and costs less, while ML raises
fewer false alarms. Music is where ML wins most clearly: DSP mistakes most
melodies for sirens. Without the vote, both react in about 1.5 s but false-alarm
more. Accuracy was scored
on recordings used for neither training nor tuning, as far as could be
checked. The sirens are worldwide, not specifically Indian ambulances. See
[`docs/results.md`](docs/results.md) for intervals, method and limits.

## Approach

- **Shared system:** dual INMP441 I2S capture, RMS gating, TDOA DoA,
  traffic state machine, ST7735S display — unchanged.
- **ML path:** exact RescuePulse pipeline — 1.04 s blocks, 64×13 MFCC,
  standardization, INT8 quantization, TFLite Micro CNN, 0.75 confidence
  gate, 4-window/3-vote consensus.
- **DSP path (Approach B):** low-latency detector — 512-pt FFT on 10 ms
  hop, adaptive noise floor, harmonic comb + valley subtraction,
  F0/modulation tracking, EMA + hysteresis + sustain debounce. No trained
  weights.
- **Corpus:** Sci Data 2022 emergency-siren/road-noise dataset (CC0)
  as primary source, with the upstream CNN's training files excluded by
  filename before splitting; a deterministic capped sample (120 siren +
  120 road-noise files, of which 119 + 119 are ≥ 3 s and usable) produces
  1,190 rows (833 clips, 238 sirens-in-noise streams, 119 noise-only
  streams; 832 dev / 358 test). Synthetic wail/yelp/hi-lo + noise remains
  as the offline fallback. Streams are 8 s after resampling (real
  recordings are shorter than 12 s); a siren recording shorter than its
  stream is looped with a 10 ms crossfaded seam so it fills the
  post-onset window. Both sides are levelled to a fixed RMS before mixing
  so the declared SNR is exact.
- **Metrics:** precision/recall/F1 per mode and SNR, false alarms/hour,
  onset-to-detection latency distribution, CPU/RAM/flash (+ power if
  hardware is available). Dev/test split by source clip; DSP tuned on
  dev only.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_upstream_assets.py
PYTHONPATH=src python scripts/verify_ml_parity.py
python corpus/fetch_public.py --dataset sci_data_2022 --extract
python corpus/build_corpus.py --raw corpus/raw --out corpus/processed \
  --manifest corpus/manifests/benchmark_v1.jsonl \
  --include-public --public-only
python corpus/build_esc50_dev.py   # labelled sirens + horns, dev only
PYTHONPATH=src python scripts/tune_dsp.py \
  --manifest corpus/manifests/benchmark_v1.jsonl \
  --manifest corpus/manifests/esc50_dev.jsonl \
  --split dev --out configs/dsp_params.json
PYTHONPATH=src python scripts/gen_dsp_params_header.py
PYTHONPATH=src python scripts/run_benchmark.py \
  --manifest corpus/manifests/benchmark_v1.jsonl \
  --split test --detector both --out results/raw
PYTHONPATH=src python scripts/run_benchmark.py \
  --manifest corpus/manifests/benchmark_v1.jsonl \
  --split test --detector ml --operating-point raw --out results/raw
PYTHONPATH=src python scripts/make_report.py \
  --manifest corpus/manifests/benchmark_v1.jsonl --split test
PYTHONPATH=src python -m pytest tests -q
pio run -e edgehax_esp32s3_pro_ml -d firmware
pio run -e edgehax_esp32s3_pro_dsp -d firmware
```

## Layout

```text
src/withoutml/   host detectors, metrics, benchmark, report
scripts/         fetch, parity, tune, benchmark, report helpers
corpus/          corpus download/build scripts + manifests
configs/         frozen tuned DSP parameters (dev-only tuning)
firmware/        derived ESP32-S3 firmware (ML/DSP compile-time switch)
reference/       pinned upstream info + asset lockfile
results/         generated tables, plots, device metrics
docs/            design spec, implementation plan, results report
tests/           host tests (no network required)
```

## License

Apache-2.0 (see `LICENSE`). Upstream RescuePulse artifacts are
Apache-2.0; see `reference/UPSTREAM.md` for attribution. Corpus audio
is used under its own licenses (primary dataset CC0) and is not
redistributed from this repo.
