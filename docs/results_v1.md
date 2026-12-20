# ML vs non-ML siren detection on ESP32-S3

> **Superseded by [results.md](results.md).** The DSP rows come from an earlier
> detector that fired on nearly all road noise. Kept for history only.

Comparison of RescuePulse's INT8 CNN siren classifier and a hand-written DSP detector on the same 16 kHz capture pipeline and the same audio, evaluated on the **test** split.

- Manifest: `corpus/manifests/benchmark_v1.jsonl` (corpus: **public**)
- Items scored: ml=358, ml-raw=358, dsp=358
- Public audio: 119 siren + 119 road-noise source recordings from the Sci Data 2022 release (16 kHz mono), split by source. Every recording whose filename appears in the upstream CNN's training manifest (`datasets/manifest.csv`, pinned commit) was excluded before splitting (`src/withoutml/leakage.py`), so neither path is scored on the other's training audio.
- Streams: 8 s streams mix a real siren over a road-noise bed drawn from the same split; a siren shorter than the post-onset window is looped with a 10 ms crossfaded seam.
- DSP thresholds tuned on the dev split only, then frozen in `configs/dsp_params.json`; the test split is evaluated once.

### Operating points

A 3 s clip is shorter than the ML detector's 4.16 s vote window (`4 × 1.04 s`), so the ML *system* cannot fire on a lone clip by construction. ML is therefore reported twice and never as a single number:

- **INT8 CNN (system vote)** — the shipped firmware path: 0.75 confidence gate plus 4-window/3-vote consensus. The only fair ML number for `stream` rows.
- **INT8 CNN (raw block)** — per-block argmax without the vote. The only meaningful ML number for 3 s `clip` rows, and an upper bound for the system vote.
- **Hand-written DSP** — its per-frame decision already is the shipped behaviour, so it has a single operating point.

## Quality by evaluation mode

| detector | operating_point | clip_n | clip_precision | clip_recall | clip_f1 | stream_n | stream_precision | stream_recall | stream_f1 |
|---|---|---|---|---|---|---|---|---|---|
| ml | default | 251 | 0.000 | 0.000 | 0.000 | 72 | 1.000 | 0.486 | 0.654 |
| ml-raw | raw | 251 | 1.000 | 0.792 | 0.884 | 72 | 1.000 | 0.861 | 0.925 |
| dsp | default | 251 | 0.864 | 0.972 | 0.915 | 72 | 1.000 | 1.000 | 1.000 |

`clip` = isolated 3 s recordings; `stream` = 8 s streams with a siren onset at a randomised phase. Compare like with like: the `clip` columns are ML-raw vs DSP, the `stream` columns are ML-system vs DSP.

## False alarms and latency

| detector | operating_point | n_false_alarms | noise_hours | false_alarms_per_hour | latency_n | latency_mean_s | latency_median_s | latency_p95_s | latency_max_s |
|---|---|---|---|---|---|---|---|---|---|
| ml | default | 0 | 0.0778 | 0.00 | 35 | 3.759 | 3.640 | 3.900 | 3.900 |
| ml-raw | raw | 0 | 0.0778 | 0.00 | 62 | 1.589 | 1.560 | 2.860 | 3.900 |
| dsp | default | 35 | 0.0778 | 450.00 | 72 | 0.110 | 0.047 | 0.721 | 1.882 |

False alarms come from noise-only streams (`noise_stream` rows); latency is onset → first decision over `stream` rows and may be negative when a detector fires before the annotated onset.

## Recall vs SNR

| detector | operating_point | recall@-5dB | recall@0dB | recall@5dB | recall@10dB | recall@15dB | recall@clean |
|---|---|---|---|---|---|---|---|
| ml | default | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ml-raw | raw | 0.528 | 0.750 | 0.806 | 0.889 | 0.889 | 0.889 |
| dsp | default | 1.000 | 1.000 | 0.972 | 0.972 | 0.944 | 0.944 |

![Recall vs SNR](../results/plots/recall_vs_snr.png)

## Per-mode detail

| detector | operating_point | mode | n | precision | recall | f1 |
|---|---|---|---|---|---|---|
| ml | default | clip | 251 | 0.000 | 0.000 | 0.000 |
| ml | default | stream | 72 | 1.000 | 0.486 | 0.654 |
| ml | default | noise_stream | 35 | 0.000 | 0.000 | 0.000 |
| ml-raw | raw | clip | 251 | 1.000 | 0.792 | 0.884 |
| ml-raw | raw | stream | 72 | 1.000 | 0.861 | 0.925 |
| ml-raw | raw | noise_stream | 35 | 0.000 | 0.000 | 0.000 |
| dsp | default | clip | 251 | 0.864 | 0.972 | 0.915 |
| dsp | default | stream | 72 | 1.000 | 1.000 | 1.000 |
| dsp | default | noise_stream | 35 | 0.000 | 0.000 | 0.000 |

`noise_stream` rows are scored only here and in the false-alarm rate: folding pure noise into precision/recall would mix "did it fire on a siren" with "did it fire on nothing".

## Recall by siren type

| detector | operating_point | recall@public |
|---|---|---|
| ml | default | 0.122 |
| ml-raw | raw | 0.809 |
| dsp | default | 0.979 |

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

- 3 s clips (ML raw block vs DSP): DSP leads on F1, 0.915 vs 0.884.
- 8 s streams (ML system vs DSP): DSP leads on F1, 1.000 vs 0.654.
- Onset → detection is faster for dsp: mean 0.110 s vs 3.759 s (ml). The ML path cannot report before its 4.16 s block plus vote window has filled.
- ml raises fewer false alarms on noise-only audio: 0.00/h vs 450.00/h (dsp).
- The DSP path needs no trained weights, no TFLite runtime and no MFCC front-end: one 512-point FFT plus a harmonic search per 10 ms frame, in a smaller binary and with a fraction of the RAM (see on-device cost above).
- The DSP thresholds were tuned on dev only and the test split was scored once; the ML constants are the upstream firmware values, never fitted here. Neither side was selected on the data it is reported on.

## Reproduce

```bash
PYTHONPATH=src python scripts/verify_ml_parity.py
# public corpus (Sci Data 2022, ~2.29 GB) — the leakage guard needs
# datasets/manifest.csv from scripts/fetch_upstream_assets.py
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
  --split test --detector ml --operating-point raw \
  --out results/raw
PYTHONPATH=src python scripts/make_report.py \
  --manifest corpus/manifests/benchmark_v1.jsonl --split test
```
