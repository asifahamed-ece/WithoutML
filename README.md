# WithoutML — ML vs non-ML siren detection on ESP32-S3

WithoutML reproduces the RescuePulse emergency-siren system with its
INT8 CNN classifier replaced by a hand-written DSP detector, then
measures both paths on identical audio. The goal is an evidence-based
answer to: *where does edge AI beat classical DSP, by how much, and
where does DSP win (latency, memory, no training data)?*

RescuePulse: <https://github.com/asifahamed-ece/RescuePulse> (pinned in
`reference/UPSTREAM.md`). This repository does not modify RescuePulse.

## Status

Design + implementation plan committed. Implementation is in progress
(host baselines → benchmark → report → firmware parity). See
`docs/superpowers/plans/2026-12-20-withoutml-ml-vs-dsp-implementation.md`
for the task list and `docs/results.md` for measured results when ready.

## Approach

- **Shared system:** dual INMP441 I2S capture, RMS gating, TDOA DoA,
  traffic state machine, ST7735S display — unchanged.
- **ML path:** exact RescuePulse pipeline — 1.04 s blocks, 64×13 MFCC,
  standardization, INT8 quantization, TFLite Micro CNN, 0.75 confidence
  gate, 4-window/3-vote consensus.
- **DSP path (Approach B):** low-latency detector — short-frame STFT,
  adaptive noise floor, harmonic comb + valley subtraction, F0/modulation
  tracking, EMA + hysteresis + sustain debounce. No trained weights.
- **Corpus:** Sci Data 2022 emergency-siren/road-noise dataset (CC0,
  1800 WAVs) as primary source; ESC-50/UrbanSound8K/local clips and
  synthetic wail/yelp/hi-lo as secondary; controlled SNR mixes.
- **Metrics:** accuracy/precision/recall/F1/FPR, false alarms/hour,
  onset-to-detection latency distribution, CPU/RAM/flash (+ power if
  hardware is available). Dev/test split by source clip; DSP tuned on
  dev only.

## Layout

```text
src/withoutml/   host detectors, metrics, benchmark, report
scripts/         fetch, parity, tune, benchmark, report helpers
corpus/          corpus download/build scripts + manifests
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
