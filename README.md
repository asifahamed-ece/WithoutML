# WithoutML — ML vs non-ML siren detection on ESP32-S3

WithoutML reproduces the RescuePulse emergency-siren system with its
INT8 CNN classifier replaced by a hand-written DSP detector, then
measures both paths on identical audio. The goal is an evidence-based
answer to: *where does edge AI beat classical DSP, by how much, and
where does DSP win (latency, memory, no training data)?*

RescuePulse: <https://github.com/asifahamed-ece/RescuePulse> (pinned in
`reference/UPSTREAM.md`). This repository does not modify RescuePulse.

## Result in one line

With the same 3-of-4 vote, **ML is far better at ignoring sounds that are not
sirens**, music most of all. **DSP is cheaper** and finds more unfamiliar
sirens. For a traffic light, where a false alarm stops traffic, ML is the
better choice.

## Final results

Both detectors use the same rule: one decision per 1.04 s block, and 3 of 4
blocks must agree.

| | ML (INT8 CNN) | DSP (hand-written) |
|---|---|---|
| **Live on the board** | | |
| Music: votes called siren (11 songs, 1x and 2x) | **3%** (4 of 123) | 66% (90 of 136) |
| Ambulance and police sirens: votes saying siren | 25 of 28 | 26 of 28 |
| Indian traffic with horns: false alarms | 0 of 28 | 0 of 28 |
| **PC final test, held-out audio** | | |
| Sirens found within 10 s (240 streams) | 29% | **53%** |
| False-alarm rate on non-siren streams (274) | **0.4%** | 10% |
| Horn streams with a false alarm | **0%** | 11% |
| **Cost on the ESP32-S3 at 160 MHz** | | |
| Time per 1.04 s block | 330 ms | **145 ms** |
| Flash, whole firmware | 622 KB | **280 KB** |
| Static RAM, whole firmware | 283.7 KB | **209.1 KB** |

![Confusion matrices](results/plots/v2/1_confusion_matrices.png)

![Music mistaken for a siren](results/plots/v2/3_music_false_alarms_live.png)

![Cost on the ESP32-S3](results/plots/v2/7_device_cost.png)

All seven figures are in [`results/plots/v2/`](results/plots/v2/), and in one PDF:
[`ml_vs_dsp_figures.pdf`](results/plots/v2/ml_vs_dsp_figures.pdf). Scores
(recall, specificity, precision, F1, balanced accuracy) are in
[`results/tables/scores_v2.md`](results/tables/scores_v2.md). Full results,
intervals and limits are in [`docs/results.md`](docs/results.md).

### Where each one wins

| | Better | Why |
|---|---|---|
| Music, singing, melodies | **ML, by far** | DSP's rule (a strong tone whose pitch slides in 500-1500 Hz) also fits melodies |
| Horns, traffic, other noise | **ML** | 0.4% vs 10% false alarms on held-out audio |
| Unfamiliar sirens | **DSP** | 53% vs 29% found within 10 s; ML misses siren types unlike its training data |
| Speed, flash, RAM | **DSP** | 2.3x faster, 55% less flash, no 200 KB tensor arena |

> **Note: electronic music that sounds like a siren.** The test included three
> electronic (NCS progressive house) tracks: Jim Yosef "Firefly", Elektronomia
> "Energy" and Janji "Heroes Tonight". Their synth leads are bright tones that
> rise and fall, which sounds much like a high-pitched siren sweep. At 2x speed
> the pitch doubles and the sweeps get faster, so they sound even more like
> one. These tracks **fooled DSP**: it called siren in 86-100% of its votes at
> 2x speed, and 71-100% at 1x. They **did not fool ML**: 0 false alarms on all
> three. The first two were chosen by search rank. "Heroes Tonight" was added
> because it had already fooled DSP in a first informal test. The only music that
> fooled ML was a flute piece (the Krishna theme), not electronic music.

ML is not perfect: one flute piece fooled it (4 of 6 votes). Neither detector
was tested on real ambulances on a road.

## How it was tested

[`docs/how-we-tested.md`](docs/how-we-tested.md) gives every step for each
firmware:

1. The board's ML correctness check.
2. Speed and memory measured on the board.
3. The final PC test on held-out audio, with a leakage check against the
   training audio.
4. Live sirens and traffic through the microphones.
5. The music test, with its protocol committed before recording.

Raw board logs are in [`results/live/`](results/live/).

## What changed in this work

- **DSP detector fixed:** it no longer fires on road noise, and a pitch-glide
  gate rejects most horns. Tuned on development audio only.
- **Equal rules:** DSP now uses the same 3-of-4 vote as ML
  (`firmware/src/siren_vote.h`).
- **ML firmware bug fixed:** the MFCC FFT buffer was not aligned for the
  ESP32-S3's vector instructions, so features on the board were wrong.
  - Before the fix: error 0.337, siren confidence 0.66, which is below the 0.75
    gate.
  - After the fix: error 0.00000, confidence 0.94, the same as the PC.
  - Upstream RescuePulse has the same code.
- **Final held-out test:** 294 FSD50K and UrbanSound8K recordings plus 60
  HornBase horn streams, with 29 possible training-audio matches removed.
- **Board tools:**
  - timing builds (`*_perf`);
  - a recorder that works through either USB socket;
  - a timestamped logger;
  - scoring scripts and the figure generator.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/fetch_upstream_assets.py
PYTHONPATH=src python scripts/verify_ml_parity.py      # ML matches the firmware
PYTHONPATH=src python scripts/run_holdout.py           # final PC test
PYTHONPATH=src python scripts/make_figures.py          # figures and scores
python -m pytest -q
pio run -e edgehax_esp32s3_pro_ml_perf -d firmware -t upload
python scripts/capture_device_log.py results/raw/device_ml.txt
```

The held-out audio is not redistributed. `corpus/holdout_v2_sources.csv` lists
every recording by FSD50K or UrbanSound8K ID.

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
