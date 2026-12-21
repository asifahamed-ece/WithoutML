# AGENTS.md — WithoutML

## Purpose

WithoutML is a controlled experiment: it compares RescuePulse's INT8 CNN
siren classifier against a hand-written, non-ML DSP siren detector on the
same ESP32-S3 capture / DoA / traffic system and the same benchmark audio.
The deliverable is a measured report (`docs/results.md`) stating where
edge AI wins and where DSP wins, with exact deltas.

This repo is separate from `asifahamed-ece/RescuePulse`. Never add or
modify files in the RescuePulse repo. Upstream is referenced at a pinned
commit only (see `reference/UPSTREAM.md`).

## Non-negotiable contracts

### ML path (exact RescuePulse parity)

- Audio: 16 kHz mono, `SR=16000`, `N_FFT=512`, `HOP=256`, `N_MELS=40`,
  `N_MFCC=13`, `N_WIN=64`, pre-emphasis `0.97`, fmin 20 Hz, fmax 8000 Hz,
  periodic Hamming window, `center=False`.
- Block: `N_SAMPLES = (64-1)*256 + 512 = 16640` (~1.04 s).
- Pre-emphasis is per-block: `y[0]=x[0]`, `y[n]=x[n]-0.97*x[n-1]`.
- MFCC order: FFT power → 40 Slaney Mel filters → `10*log10` →
  block-wide top-dB floor (`max - 80`) → orthonormal DCT-II (13×40).
- Standardization uses train-set per-coefficient `g_mfcc_mu` /
  `g_mfcc_std` from the committed `model_config.h`; quantization uses
  `g_in_scale`, `g_in_zp`, `g_out_scale`, `g_out_zp` from the same file.
- Model input is exactly 832 int8 values `(64,13)`; output is 2 int8.
- Vote rule: `RMS_THRESHOLD=0.02`, `CONF_THRESHOLD=0.75`, `VOTE_WINDOWS=4`,
  `VOTE_THRESH=3`. Quiet frames reset both counters. Decision evaluated
  at the 4-frame boundary only.
- Parity bar: C/Python MFCC relative L2 error < 0.01 on the upstream
  siren/noise test vectors, and predicted class must match expected.
  Never claim a comparison result before parity passes.

### DSP path (non-ML, no trained weights)

- 512-pt FFT, hop 160 samples (10 ms), Hann window.
- Features: RMS gate, siren-band energy ratio, noise-floor SNR,
  harmonic comb with valley subtraction, F0 tracking.
- Temporal logic: EMA confidence + hysteresis + sustain counters +
  pitch-glide gate (`GlideGate`) so steady tones and horns do not trigger.
  Two-tone (hi-lo) sirens do not glide and are a known miss.
- Block vote: same 3-of-4 rule as the ML path (`firmware/src/siren_vote.h`),
  with quiet blocks resetting it, so both detectors are compared equally.
- All thresholds tuned on the **dev split only**, then frozen in
  `configs/dsp_params.json`. Test split is evaluated once, never tuned on.
- Source clips (and everything derived from them) must not cross the
  dev/test split. Leakage is a correctness bug.

## Architecture map

- `src/withoutml/` — host Python: corpus, ML baseline, DSP detector,
  metrics, benchmark, report.
- `scripts/` — fetch upstream assets, build corpus, verify parity,
  tune DSP, run benchmark, make report, parse device logs.
- `firmware/` — derived PlatformIO/ESP-IDF project copied from pinned
  RescuePulse `Rescue_Pulse_PIO/` plus the DSP detector and a
  compile-time ML/DSP selector.
- `corpus/` — download/build scripts + committed manifests only;
  audio itself is gitignored.
- `reference/` — upstream pin + lockfile; downloaded binaries gitignored.
- `results/` — generated tables/plots/device metrics.
- `tests/` — host unit/parity tests; must not require network.

## Build / test workflow

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_upstream_assets.py
python scripts/verify_ml_parity.py
python corpus/build_corpus.py --raw corpus/raw --out corpus/processed \
  --manifest corpus/manifests/benchmark_v1.jsonl
python scripts/tune_dsp.py --manifest corpus/manifests/benchmark_v1.jsonl \
  --split dev --out configs/dsp_params.json
python scripts/run_benchmark.py --split test
python scripts/make_report.py
pytest -q
pio run -e edgehax_esp32s3_pro_ml -d firmware
pio run -e edgehax_esp32s3_pro_dsp -d firmware
```

## Known pitfalls

- `LATENCY_ANALYSIS.md` in RescuePulse is partially stale (5-window
  capture); shipped firmware is 4-window/3-vote. Trust code constants.
- RescuePulse's README serial log is stale/spliced (`[n/5]`, ~5.2 s
  spacing). Trust `main.c`, not the log.
- `gen_mfcc_test_vectors.py` writes to a stale `firmware/main/` path;
  committed test vectors live under `Rescue_Pulse_PIO/src/`. Use the
  committed headers, do not regenerate blindly.
- Generated artifacts exist in duplicate (`models/` vs `src/`). The
  firmware build uses `src/` copies; keep them in sync via the fetch script.
- 3 s clips are shorter than the 4.16 s ML vote window. Report ML raw-block
  and ML-system results separately; use long streams for system latency.
- ESP32-S3 has no separate DSP core or NPU: DSP and NN both run on the
  dual Xtensa LX7 cores using PIE SIMD instructions via ESP-DSP/ESP-NN.
  Measure CPU cost; never assume DSP is cheaper.
- Commit messages: one line, imperative, ≤72 chars, no trailers.

## Safe-change rules

- Never hand-edit generated files (`model_data.cc`, `model_config.h`,
  `mel_tables.h`, `test_vectors.h`, `firmware/src/dsp_params.h`).
  Regenerate them from their scripts instead.
- Never change an ML parity constant without re-running parity tests and
  updating this file in the same commit.
- Never tune on test data. Never cherry-pick clips.
- Subagents own disjoint files only and never commit; the primary agent
  reviews diffs, then commits per task so any state can be restored.
