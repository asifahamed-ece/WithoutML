# WithoutML Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development or superpowers:executing-plans
> to implement this plan task-by-task. Steps use checkbox syntax.

**Goal:** Measured comparison of RescuePulse's INT8 CNN vs a hand-written
DSP siren detector on identical ESP32-S3 system + audio.

**Architecture:** Separate Python repo (`asifahamed-ece/WithoutML`) with
host ML/DSP baselines, corpus builder, metrics/reporting; derived
PlatformIO firmware with compile-time ML/DSP selector.

**Tech Stack:** Python 3.11+ (numpy, scipy, librosa, soundfile,
tensorflow, matplotlib, pytest), PlatformIO + ESP-IDF, ESP-DSP.

**Spec:** `docs/superpowers/specs/2026-12-20-withoutml-ml-vs-dsp-design.md`

## Global Constraints

- Never modify `asifahamed-ece/RescuePulse`; upstream pinned at
  `4f580a6d646d8baa831073b49fee791f3e9b249f` with Apache-2.0 attribution.
- ML constants exact (SR 16000, FFT 512, HOP 256, MELS 40, MFCC 13,
  WIN 64, pre-emph 0.97, fmin 20, fmax 8000, N_SAMPLES 16640,
  RMS 0.02, CONF 0.75, VOTE 4/3; committed model_config.h values).
- DSP uses no trained weights; tuned on dev only, frozen before test.
- Audio/features gitignored; manifests/checksums/scripts committed.
- Seed 42 everywhere; offline unit tests.
- Commits: one line, imperative, ≤72 chars, no trailers. Subagents
  never commit; primary commits per task after review (rollback points).

## Review Focus

- Quiet/short audio must not crash or latch; RMS gate + clear state deterministic.
- 3 s clips < 4.16 s ML vote window; report raw-block vs system separately.
- Latency varies with onset phase vs 1.04 s block; report across phases.
- Threshold boundaries (`>=`, frame counts, resets) must match the rule.
- No source clip may cross dev/test; leakage is a correctness bug.

---

### Task 1: Bootstrap + pinned upstream assets

Files: `.gitignore`, `requirements.txt`, `pyproject.toml`,
`reference/UPSTREAM.md`, `reference/upstream.lock.json`,
`src/withoutml/__init__.py`, `src/withoutml/paths.py`,
`scripts/fetch_upstream_assets.py`, `tests/test_upstream_manifest.py`

Interfaces: `paths.REPO_ROOT/UPSTREAM_DIR/CORPUS_RAW/CORPUS_PROCESSED`;
`fetch_upstream_assets.fetch_all() -> dict[str, Path]`. Assets:
`models/siren_classifier_quantized.tflite`, `models/model_config.h`,
`Rescue_Pulse_PIO/src/mel_tables.h`, `.../test_vectors.h`,
`.../model_data.cc` at the pinned commit.

Steps: write manifest test (pinned SHA + paths); fetch assets + write
lockfile (size, sha256); re-run verifies; commit.

### Task 2: Corpus download/build + manifests

Files: `corpus/fetch_public.py`, `corpus/build_corpus.py`,
`src/withoutml/corpus.py`, `tests/test_corpus_build.py`, `corpus/README.md`

Interfaces: `fetch_public.py --dataset sci_data_2022 --out corpus/raw`
(figshare 19291472; fall back to synthetic-only if download blocked,
provenance recorded); `build_corpus.py --raw ... --out ... --manifest
corpus/manifests/benchmark_v1.jsonl`. Record fields: `item_id, path,
label, split, mode, snr_db, siren_type, noise_type, onset_s,
duration_s, source_id, sha256`. SNRs [-5,0,5,10,15] dB (±1 dB);
synthetic wail/yelp/hi_lo; 12 s streams over ML phases; noise streams.

Steps: fixtures; 70/30 source split seed 42; assert no source crosses
split; test; commit.

### Task 3: Metrics primitives

Files: `src/withoutml/metrics.py`, `tests/test_metrics.py`

Interfaces: `confusion_counts`, `binary_metrics` (accuracy, precision,
recall, f1, fpr, tpr), `latency_stats` (mean/median/p90/p95/max),
`bootstrap_ci(..., seed=42)`, `false_alarms_per_hour`.

Steps: known-matrix test (TP=FN=FP=TN=1 → F1 0.5); degenerate cases
finite; FA/h; test; commit.

### Task 4: Exact ML baseline + parity

Files: `src/withoutml/upstream_config.py`, `src/withoutml/ml_detector.py`,
`scripts/parse_c_header_array.py`, `scripts/verify_ml_parity.py`,
`tests/test_ml_parity.py`

Interfaces: `extract_mfcc_block(pcm)->(64,13)`;
`quantize_mfcc(int8)`; `dequantize_output(q)->(2,)`;
`MlDetector.score_block/process_stream` with 4/3 vote + reset rules.

Steps: parse test vectors; MFCC rel L2 < 0.01; class match; constants
match fetched header; vote boundary tests; commit.

### Task 5: Host DSP features

Files: `src/withoutml/dsp_detector.py`, `tests/test_dsp_features.py`

Interfaces: `DspConfig` (frame 512, hop 160, Hann, band 300–4000,
f0 300–1800, harmonics 4, harm_ref 4.5, snr_ref 25, EMA/hysteresis/
sustain/track params); `FrameFeatures(rms, band_ratio, noise_floor,
snr, harmonic_score, f0_hz, raw_conf)`; `extract_frame_features`;
`DspDetector.process_stream -> DetectionTrace`.
Rules: 257-bin PSD; noise floor = 20th pct bins 1–256;
`peak(bin)=max PSD[bin-1:bin+2]`;
`score=Σ_h(peak(h·f0)−peak((h+.5)·f0))/(4·mean)`;
`raw_conf=0.5·clip(score/4.5)+0.3·clip(snr/25)+0.2·clip((band−.35)/.20)`.

Steps: harmonic tone test; noise/quiet test; test; commit.

### Task 6: DSP temporal logic + dev tuning

Files: modify `dsp_detector.py`; `scripts/tune_dsp.py`,
`configs/dsp_params.json`, `tests/test_dsp_temporal.py`,
`tests/test_tuning_no_test_leak.py`

Rules: EMA + rolling f0-span gate (steady tones rejected) +
hysteresis + sustain; tuner reads dev only, maximizes dev F1,
tie-break latency; writes frozen JSON.

Steps: sustain/exact-threshold/quiet/steady-tone tests; tune; leakage
test; commit.

### Task 7: Benchmark runner

Files: `src/withoutml/benchmark.py`, `scripts/run_benchmark.py`,
`tests/test_benchmark_runner.py`

Interfaces: `run_benchmark(detector, manifest, split, out) -> Path`;
CSV columns `item_id, detector, split, mode, label, pred, score,
detected, latency_s, snr_db, siren_type, noise_type, operating_point`.
Modes: clip (ML raw-block + system-vote variants), stream (latency
over phases, misses counted), noise_stream (FA/hour).

Steps: fixture determinism; tuner cannot see test; miss handling;
test; commit.

### Task 8: Report + plots

Files: `src/withoutml/report.py`, `scripts/make_report.py`,
`tests/test_report.py`; outputs `docs/results.md`,
`results/plots/{recall_vs_snr,pr_curve,latency_cdf}.png`,
`results/tables/*.csv`.

Steps: fixture generation test (headings + files); generate; commit.

### Task 9: Firmware derived project

Files: `firmware/` from pinned `Rescue_Pulse_PIO/` (src + config;
exclude managed_components); `firmware/src/siren_dsp.{c,h}`,
`firmware/src/dsp_params.h` (generated),
`scripts/gen_dsp_params_header.py`, `tests/test_dsp_param_header.py`;
ML/DSP envs in `firmware/platformio.ini`; selector in `main.c`.

Interfaces: `siren_dsp_init()`;
`siren_dsp_process(pcm, n, &score, &f0_hz) -> bool`.

Steps: C detector (ESP-DSP FFT, static buffers, same rules);
generate header + `--check`; `pio run` both envs; commit.

### Task 10: Device instrumentation + parser

Files: `RP_PERF` logging in `main.c`/`siren_dsp.c`;
`scripts/parse_device_metrics.py`, `tests/test_parse_device_metrics.py`,
`docs/hardware-measurement.md`; output `results/device_metrics.json`
(or explicit PENDING section when no board is attached).

Steps: fixture-log parser test; capture instructions; commit.

### Task 11: Final verification + release

Steps: `pytest -q`; parity PASS; tune-dev → benchmark-test →
report; `git ls-files` shows no audio; review docs/results.md deltas;
single-line commit; tag `v0.1.0`.
