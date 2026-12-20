# WithoutML — ML vs non-ML siren detection on ESP32-S3

WithoutML reproduces the RescuePulse emergency-siren system with its
INT8 CNN classifier replaced by a hand-written DSP detector, then
measures both paths on identical audio. The goal is an evidence-based
answer to: *where does edge AI beat classical DSP, by how much, and
where does DSP win (latency, memory, no training data)?*

RescuePulse: <https://github.com/asifahamed-ece/RescuePulse> (pinned in
`reference/UPSTREAM.md`). This repository does not modify RescuePulse.

## Status

All implementation tasks are complete except on-device measurement:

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
- **Results:** `docs/results.md` — generated from `results/raw` by
  `scripts/make_report.py`, with tables in `results/tables/` and plots in
  `results/plots/`.
- **Host test suite:** `PYTHONPATH=src python -m pytest tests -q` —
  208 offline tests pass (no network, no audio download required).
- **Not done (needs hardware):** on-device timing/CPU/RAM measurements.
  No ESP32-S3 was attached, so `results/device_metrics.json` is explicitly
  `PENDING`; `docs/hardware-measurement.md` is the runbook to fill it in.

## Measured results (test split, 39 items)

| operating point | 3 s clip F1 | 12 s stream F1 | stream latency (mean) | false alarms/h |
|---|---|---|---|---|
| INT8 CNN, system vote | 0.000 | 0.889 | 3.662 s | 0.00 |
| INT8 CNN, raw block | 0.941 | 0.966 | 1.356 s | 0.00 |
| Hand-written DSP | 0.973 | 1.000 | 0.031 s | 200.00 |

Read `docs/results.md` before quoting these numbers — it explains why ML
is reported twice (3 s clips are shorter than its 4.16 s vote window) and
carries a corpus-provenance warning.

> **Corpus caveat:** the audio on disk is the **synthetic fallback
> corpus** (`corpus/manifests/benchmark_v1.jsonl`, 78 dev / 39 test rows),
> not the 2.29 GB public Sci Data 2022 dataset. `corpus/README.md` states
> that synthetic numbers are a pipeline smoke test and must not be
> reported as ML-vs-DSP findings. The firmware build sizes (flash 59.3 %
> ML / 26.6 % DSP, RAM 86.6 % / 63.8 %) are real and measured.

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
  filename before splitting; deterministic capped sample of 120 siren +
  120 road-noise source recordings produces 1,190 rows (833 clips, 238
  sirens-in-noise streams, 119 noise-only streams; 832 dev / 358 test).
  Synthetic wail/yelp/hi-lo + noise remains as the offline fallback.
  Streams are 8 s after resampling (real recordings are shorter than
  12 s); a siren recording shorter than its stream is looped with a 10 ms
  crossfaded seam so it fills the post-onset window. Both sides are
  levelled to a fixed RMS before mixing so the declared SNR is exact.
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
PYTHONPATH=src python scripts/tune_dsp.py \
  --manifest corpus/manifests/benchmark_v1.jsonl \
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
