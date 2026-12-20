# WithoutML Design: ML vs non-ML siren detection on ESP32-S3

Date: 2026-12-20
Status: approved direction (Approach B), pending implementation.

## 1. Intent

Build a credible, measured comparison between RescuePulse's existing
INT8 CNN siren classifier and a hand-written DSP siren detector, on the
same ESP32-S3 capture/DoA/traffic system and the same audio corpus.
Outcome: a report (`docs/results.md`) that quantifies where edge AI
wins and where DSP wins, with exact deltas.

This is a **separate repository** (`asifahamed-ece/WithoutML`). The
RescuePulse repo is never modified. Upstream is pinned at commit
`4f580a6d646d8baa831073b49fee791f3e9b249f`.

## 2. What stays identical / what changes

Unchanged: dual INMP441 stereo I2S capture, ping-pong buffers, RMS
gating, TDOA DoA, traffic state machine, display, GPIO mapping, 16 kHz
audio.

Swapped: only the siren-decision block.

- **ML path (exact):** 1.04 s blocks (`N_SAMPLES=16640`), 64×13 MFCC,
  per-coefficient standardization, INT8 affine quantization, TFLite
  Micro CNN, 0.75 confidence gate, 4-window/3-vote consensus.
- **DSP path (Approach B):** short-frame detector — 512-pt FFT, 10 ms
  hop, Hann window, adaptive noise floor, siren-band concentration,
  harmonic comb with valley subtraction, F0 + modulation tracking,
  EMA + hysteresis + sustain debounce. Deterministic score, no trained
  weights. It owns its temporal logic; forcing it through the ML
  4×1.04 s vote would erase its latency advantage by construction.
  The external traffic/DoA layer stays the same.

Reporting is at two levels: detector-level (raw decisions/scores) and
system-level (after each path's own decision logic, driving the same
traffic layer).

## 3. Approaches considered

- **A. Equal-frame swap:** same 1.04 s window/MFCC, CNN replaced by
  hand rules. Cleanest attribution, but both paths share latency;
  rejected as the main comparison (kept only as a mental ablation).
- **B. Purpose-built low-latency DSP detector (chosen):** real
  system-level trade-off — DSP may win latency/RAM/compute while ML
  wins robustness/generalization.
- **C. A + B:** strongest evidence, most work; B first, A only if time.

## 4. Hardware facts (verified)

- ESP32-S3 (N16R8): dual-core Xtensa LX7 @ 240 MHz, 512 KB SRAM,
  16 MB flash, 8 MB octal PSRAM. **No separate DSP core, no NPU.**
- Acceleration is **PIE SIMD vector instructions** in the LX7 cores
  (8×128-bit registers, 8/16/32-bit lanes, MAC accumulators), used via
  ESP-DSP / ESP-NN. Espressif describes ESP-DSP as a library that lets
  the CPUs be used "as DSPs in efficient way."
- ESP-DSP ESP32-S3 benchmarks: `dsps_fft2r_fc32` 512 complex ≈ 44,594
  cycles (~0.186 ms @ 240 MHz); 1024 complex ≈ 97,847 cycles (~0.41 ms);
  16-bit fixed-point 512 complex ≈ 7,294 cycles. Short-hop FFT DSP is
  therefore feasible, but real per-frame cost must be measured.
- Espressif has **no official ESP32-S3 siren classifier example**
  (forum-confirmed: start from ESP-DSP/ESP-ADF).

## 5. Prior art used as building blocks

- **Batear** (ESP32-S3, MIT): 1024-pt ESP-DSP FFT, PSD noise floor,
  f0 search 180–2400 Hz, harmonic ladder (h2 ≥ 0.07, h3 ≥ 0.035,
  peak SNR ≥ 4), EMA confidence, hysteresis 0.30/0.18, sustain 2/8
  frames, 100 ms hop. Drone detector; structure reused, targets changed.
- **ESP32 Baby Cry Detector**: 512-pt FFT per 32 ms; RMS + band-energy
  gates; harmonic score `Σ[peak(h·f0) − peak((h+½)·f0)]/(4·avg)` over
  4 harmonics; meter/hold debounce; PC simulator pattern.
- **ESP32 Acoustic Drone Detector**: two INMP441 mics (same as
  RescuePulse), adaptive background, FM tracking, two-mic agreement,
  rolling evidence — closest hardware analogue.
- **Classical siren literature:** Goertzel + sliding window for wail;
  envelope/threshold-crossing-rate yelp detectors (MDPI Symmetry 2026:
  on >1000 real recordings, TPR 0.881 @ FPR 0.01, MCC 0.899, yelp-only,
  analog/embedded hardware, not ESP32-S3). Lesson: a narrow-domain DSP
  detector can be strong — the baseline must not be a strawman, and
  results must be sliced by siren type.

## 6. Benchmark corpus

Primary (new finding): **Large-scale audio dataset for emergency
vehicle sirens and road noises** (Asif et al., *Scientific Data* 2022,
DOI `10.1038/s41597-022-01727-2`; figshare `10.6084/m9.figshare.19291472`):
1800 WAV files, siren vs road-noise classes, 48 kHz, 3–15 s, CC0,
~2.14 GB. Resampled to 16 kHz mono for evaluation.

Secondary: ESC-50 (siren + urban classes, CC BY-NC; ESC-10 subset CC BY)
and UrbanSound8K (siren + urban classes; research license) as
hard-negative/type-coverage sets; local real recordings; synthetic
wail/yelp/hi-lo sweeps with harmonics; white/pink/brown noise.

Evaluation shapes:

1. **Clip/window:** 3 s segments; precision/recall/F1/confusion matrix.
   ML reported as raw-block and system-vote variants (3 s < 4.16 s vote
   window, so system vote cannot fire on a lone 3 s clip).
2. **Streaming events:** 10–30 s streams, siren onset at varied phase
   relative to the ML 1.04 s block; onset-to-detection latency
   distribution; noise-only streams for false alarms/hour.
3. **SNR slices:** clean, +15, +10, +5, 0, −5 dB mixes.

Split: stratified dev/test by **source clip** (70/30, seed 42). All
derived mixes/streams inherit their source split. DSP thresholds tuned
on dev only; test evaluated once. Audio is downloaded locally and
gitignored; manifests + checksums are committed.

## 7. Metrics

- Quality: accuracy, precision, recall, F1, FPR/TPR, MCC, confusion
  matrices, PR curves; sliced by SNR, siren type, noise type, condition.
  F1/recall/etc. apply identically to DSP: any binary decision scored
  against ground truth yields TP/FP/FN/TN. DSP thresholds select the
  operating point on dev; curves are reported so the comparison is not
  tied to one threshold.
- Latency: onset → confirmed detection (mean/median/p90/p95/max),
  onset → clear; across onset phases.
- Cost: per-frame/per-block CPU time, static RAM, flash, stack;
  power only if measurement hardware is available.
- Operating curves: sweep DSP thresholds/debounce and ML
  confidence/vote on dev to compare Pareto fronts.

## 8. Repo layout

```text
WithoutML/
├── AGENTS.md, README.md, LICENSE, .gitignore
├── docs/superpowers/specs/ + plans/, docs/results.md
├── corpus/      fetch/build scripts + manifests (audio gitignored)
├── reference/   UPSTREAM.md + upstream.lock.json (binaries gitignored)
├── src/withoutml/  corpus, ml_detector, dsp_detector, metrics,
│                   benchmark, report, paths, upstream_config
├── scripts/     fetch, parity, tune, benchmark, report, parsers
├── firmware/    derived PlatformIO project (ML/DSP switch)
├── results/     generated tables/plots/device metrics
└── tests/       host tests (offline)
```

## 9. Validation & truthfulness

- ML baseline must pass upstream parity (MFCC rel. L2 < 1%, expected
  classes) before any comparison claim.
- DSP C must match the Python reference within tolerance.
- No tuning on test; no cherry-picked clips; report failures too.
- The corpus is independent of RescuePulse's (unavailable) training
  data: results measure generalization/trade-offs, not a reproduction
  of RescuePulse's training accuracy. Stale numbers in the upstream
  README/`LATENCY_ANALYSIS.md` (5-window capture, spliced log) are
  treated as stale; code constants win.

## 10. Non-goals

- Retraining/changing the ML model; changing DoA/traffic logic;
  modifying the RescuePulse repo; road-safety certification; a
  universal "AI is better" claim.

## 11. Risks

- No ESP32-S3 connected at plan time → host parity + algorithmic
  latency first; device timing/power later (marked pending until measured).
- Figshare 2.14 GB download may be slow/blocked → synthetic + local
  fallback corpus keeps the pipeline runnable; provenance recorded.
- Bad split hygiene is the top validity risk → source-level splits +
  leakage tests.
