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

## Measured results — host software benchmark

> **Outdated DSP numbers:** the DSP rows below and in `docs/results.md` come
> from an earlier detector that fired on nearly all road noise (33 of 35 noise
> clips, all 35 noise streams). Its scoring and tuning have since been fixed,
> but the new detector has not been benchmarked on held-out test data yet.
> It now needs a smoothly gliding pitch, which rejects horns but also misses
> two-tone (hi-lo) sirens.

Run on the **public** Sci Data 2022 test split (358 items: 251 3 s clips,
72 siren-in-noise 8 s streams, 35 noise-only 8 s streams), using the
frozen `configs/dsp_params.json` tuned on the 832-item dev split only
(dev F1 0.887). Test split scored once.

| operating point | 3 s clip F1 | 8 s stream F1 | stream latency (mean) | false alarms/h |
|---|---|---|---|---|
| INT8 CNN, system vote | 0.000 | 0.654 | 3.759 s | 0.00 |
| INT8 CNN, raw block | 0.884 | 0.925 | 1.589 s | 0.00 |
| Hand-written DSP | 0.915 | 1.000 | 0.110 s | 450.00 |

Recall @ SNR (clips):

| detector | −5 dB | 0 dB | 5 dB | 10 dB | 15 dB | clean |
|---|---|---|---|---|---|---|
| INT8 CNN, raw block | 0.528 | 0.750 | 0.806 | 0.889 | 0.889 | 0.889 |
| Hand-written DSP | 1.000 | 1.000 | 0.972 | 0.972 | 0.944 | 0.944 |

Read `docs/results.md` before quoting these numbers — it explains why ML
is reported twice (3 s clips are shorter than the 4.16 s vote window),
carries the full tables/plots, and states the leakage guard.

> **Corpus and leakage caveat:** the manifest
> (`corpus/manifests/benchmark_v1.jsonl`, 832 dev / 358 test rows) is
> built from the Sci Data 2022 public recordings (119 siren + 119
> road-noise source recordings after exclusion). RescuePulse's pinned
> `datasets/manifest.csv` is the manifest its CNN was trained from;
> 730 of 902 road-noise and 50 of 932 siren files in this release share
> an exact filename with it, so every one of those files was **excluded
> before splitting** (`src/withoutml/leakage.py`) — the CNN is never
> scored on its own training audio. Streams are 8 s (real recordings are
> too short for 12 s); short sirens are looped with a 10 ms crossfade so
> they fill the post-onset window. The DSP was tuned on dev only; the
> test split was evaluated once. On-device measurements remain
> `PENDING` (no ESP32-S3 attached); the firmware sizes below are from
> `pio run` and are real.

### Host software test suite

```text
PYTHONPATH=src python -m pytest tests -q      -> 208 passed (offline, no network)
PYTHONPATH=src python scripts/verify_ml_parity.py -> PASS
    MFCC rel L2 8.44e-8 (siren) / 7.36e-8 (noise), class match
PYTHONPATH=src python scripts/gen_dsp_params_header.py --check -> up to date
pio run -e edgehax_esp32s3_pro_ml  -> flash 59.3 % (622 KB), RAM 86.6 % (284 KB)
pio run -e edgehax_esp32s3_pro_dsp -> flash 26.6 % (279 KB), RAM 63.8 % (209 KB)
```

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
