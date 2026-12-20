# ML vs non-ML siren detection on ESP32-S3

> **Pipeline smoke test — not benchmark evidence.** These numbers were produced on the **synthetic fallback corpus**, not the public dataset. `corpus/README.md` is explicit that synthetic results must never be reported as ML-vs-DSP findings: they exercise the whole pipeline and the tuner on generated wail/yelp/hi-lo sweeps and white/pink/brown noise, which are far easier than real emergency recordings. Treat the direction of each delta as a hint and the magnitudes as meaningless until the run is repeated on `10.6084/m9.figshare.19291472`.

Comparison of RescuePulse's INT8 CNN siren classifier and a hand-written DSP detector on the same 16 kHz capture pipeline and the same audio, evaluated on the **test** split.

- Manifest: `corpus/manifests/benchmark_v1.jsonl` (corpus: **synthetic**)
- Items scored: ml=39, ml-raw=39, dsp=39
- DSP thresholds tuned on the dev split only, then frozen in `configs/dsp_params.json`; the test split is evaluated once.

### Operating points

A 3 s clip is shorter than the ML detector's 4.16 s vote window (`4 × 1.04 s`), so the ML *system* cannot fire on a lone clip by construction. ML is therefore reported twice and never as a single number:

- **INT8 CNN (system vote)** — the shipped firmware path: 0.75 confidence gate plus 4-window/3-vote consensus. The only fair ML number for `stream` rows.
- **INT8 CNN (raw block)** — per-block argmax without the vote. The only meaningful ML number for 3 s `clip` rows, and an upper bound for the system vote.
- **Hand-written DSP** — its per-frame decision already is the shipped behaviour, so it has a single operating point.

## Quality by evaluation mode

| detector | operating_point | clip_n | clip_precision | clip_recall | clip_f1 | stream_n | stream_precision | stream_recall | stream_f1 |
|---|---|---|---|---|---|---|---|---|---|
| ml | default | 21 | 0.000 | 0.000 | 0.000 | 15 | 1.000 | 0.800 | 0.889 |
| ml-raw | raw | 21 | 1.000 | 0.889 | 0.941 | 15 | 1.000 | 0.933 | 0.966 |
| dsp | default | 21 | 0.947 | 1.000 | 0.973 | 15 | 1.000 | 1.000 | 1.000 |

`clip` = isolated 3 s recordings; `stream` = 12 s recordings with a siren onset at a randomised phase. Compare like with like: the `clip` columns are ML-raw vs DSP, the `stream` columns are ML-system vs DSP.

## False alarms and latency

| detector | operating_point | n_false_alarms | noise_hours | false_alarms_per_hour | latency_n | latency_mean_s | latency_median_s | latency_p95_s | latency_max_s |
|---|---|---|---|---|---|---|---|---|---|
| ml | default | 0 | 0.0100 | 0.00 | 12 | 3.662 | 3.640 | 4.160 | 4.160 |
| ml-raw | raw | 0 | 0.0100 | 0.00 | 14 | 1.356 | 1.300 | 2.080 | 2.080 |
| dsp | default | 2 | 0.0100 | 200.00 | 15 | 0.031 | 0.042 | 0.526 | 0.582 |

False alarms come from noise-only streams (`noise_stream` rows); latency is onset → first decision over `stream` rows and may be negative when a detector fires before the annotated onset.

## Recall vs SNR

| detector | operating_point | recall@-5dB | recall@0dB | recall@5dB | recall@10dB | recall@15dB | recall@clean |
|---|---|---|---|---|---|---|---|
| ml | default | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ml-raw | raw | 0.667 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 |
| dsp | default | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

![Recall vs SNR](../results/plots/recall_vs_snr.png)

## Per-mode detail

| detector | operating_point | mode | n | precision | recall | f1 |
|---|---|---|---|---|---|---|
| ml | default | clip | 21 | 0.000 | 0.000 | 0.000 |
| ml | default | stream | 15 | 1.000 | 0.800 | 0.889 |
| ml | default | noise_stream | 3 | 0.000 | 0.000 | 0.000 |
| ml-raw | raw | clip | 21 | 1.000 | 0.889 | 0.941 |
| ml-raw | raw | stream | 15 | 1.000 | 0.933 | 0.966 |
| ml-raw | raw | noise_stream | 3 | 0.000 | 0.000 | 0.000 |
| dsp | default | clip | 21 | 0.947 | 1.000 | 0.973 |
| dsp | default | stream | 15 | 1.000 | 1.000 | 1.000 |
| dsp | default | noise_stream | 3 | 0.000 | 0.000 | 0.000 |

`noise_stream` rows are scored only here and in the false-alarm rate: folding pure noise into precision/recall would mix "did it fire on a siren" with "did it fire on nothing".

## Recall by siren type

| detector | operating_point | recall@hi_lo | recall@wail |
|---|---|---|---|
| ml | default | 0.409 | 0.273 |
| ml-raw | raw | 0.955 | 0.818 |
| dsp | default | 1.000 | 1.000 |

![Precision-Recall](../results/plots/pr_curve.png)

![Latency CDF](../results/plots/latency_cdf.png)

## On-device cost

**PENDING — no ESP32-S3 attached.** `results/device_metrics.json` records the measurement as pending. Flash an env, capture the `RP_PERF` serial log and run `scripts/parse_device_metrics.py` (see `docs/hardware-measurement.md`). Until then the only on-device numbers available are the static build sizes:

| env | flash used | RAM used |
|---|---|---|
| `edgehax_esp32s3_pro_ml` | 59.3 % (622 KB) | 86.6 % (284 KB) |
| `edgehax_esp32s3_pro_dsp` | 26.6 % (279 KB) | 63.8 % (209 KB) |

Both figures come from the `pio run` size report and are reproducible with `pio run -e <env> -d firmware`.

## Where ML wins / where DSP wins

- 3 s clips (ML raw block vs DSP): DSP leads on F1, 0.973 vs 0.941.
- 12 s streams (ML system vs DSP): DSP leads on F1, 1.000 vs 0.889.
- Onset → detection is faster for dsp: mean 0.031 s vs 3.662 s (ml). The ML path cannot report before its 4.16 s block plus vote window has filled.
- ml raises fewer false alarms on noise-only audio: 0.00/h vs 200.00/h (dsp).
- The DSP path needs no trained weights, no TFLite runtime and no MFCC front-end: one 512-point FFT plus a harmonic search per 10 ms frame, in a smaller binary and with a fraction of the RAM (see on-device cost above).
- The DSP thresholds were tuned on dev only and the test split was scored once; the ML constants are the upstream firmware values, never fitted here. Neither side was selected on the data it is reported on.

## Reproduce

```bash
PYTHONPATH=src python scripts/verify_ml_parity.py
PYTHONPATH=src python scripts/tune_dsp.py \
  --manifest corpus/manifests/benchmark_v1.jsonl \
  --split dev --out configs/dsp_params.json
PYTHONPATH=src python scripts/gen_dsp_params_header.py
PYTHONPATH=src python scripts/run_benchmark.py \
  --manifest corpus/manifests/benchmark_v1.jsonl \
  --split test --detector both --out results/raw
PYTHONPATH=src python scripts/run_benchmark.py \
  --manifest corpus/manifests/benchmark_v1.jsonl \
  --split test --detector ml --operating-point raw \
  --out results/raw
PYTHONPATH=src python scripts/make_report.py \
  --manifest corpus/manifests/benchmark_v1.jsonl --split test
```
