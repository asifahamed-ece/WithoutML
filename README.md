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
sirens**, music most of all. Both caught the sirens. **DSP is cheaper** to run.
For a traffic light, where a false alarm stops traffic, ML is the better
choice.

## Final results

All results were measured on the ESP32-S3. Both detectors use the same rule:
one decision per 1.04 s block, and 3 of 4 blocks must agree.

| | ML (INT8 CNN) | DSP (hand-written) | Winner |
|---|---|---|---|
| **Catching sirens** (higher is better) | | | |
| Ambulance and police: votes that said siren | 89% (25 of 28) | 93% (26 of 28) | About equal |
| **False alarms: wrongly calling a sound a siren** (lower is better) | | | |
| Music, 11 songs at 1x and 2x | **3%** (4 of 123) | 66% (90 of 136) | **ML** |
| Nonstop horns, same clip, video demo (one run each) | 0 in about 58 s | 2 in about 59 s | Leans ML |
| Indian traffic clip, after the vote | 0 of 28 | 0 of 28 | Equal |
| Same clip, single blocks before the vote | **3%** (4 of 115) | 10% (11 of 115) | **ML** |
| **Overall scores, all live votes** (higher is better) | | | |
| Accuracy | **96%** (172 of 179) | 52% (100 of 192) | **ML** |
| Balanced accuracy | **93%** | 69% | **ML** |
| Precision: when it says siren, how often it is right | **86%** | 22% | **ML** |
| F1 | **88%** | 36% | **ML** |
| **Cost on the ESP32-S3 at 160 MHz** (lower is better) | | | |
| Time per 1.04 s block | 330 ms | **145 ms** | **DSP** |
| Flash, whole firmware | 622 KB | **280 KB** | **DSP** |
| Static RAM, whole firmware | 283.7 KB | **209.1 KB** | **DSP** |

**How to read it:** a high music percentage is bad. DSP's 66% means it mistook
music for a siren in about two of every three votes; ML did so in 3%.

![Confusion matrices](results/plots/v2/1_confusion_matrices.png)

![Scores](results/plots/v2/2_scores.png)

![Music mistaken for a siren](results/plots/v2/3_music_false_alarms_live.png)

![Cost on the ESP32-S3](results/plots/v2/4_device_cost.png)

All four figures are in [`results/plots/v2/`](results/plots/v2/), and in one PDF:
[`ml_vs_dsp_figures.pdf`](results/plots/v2/ml_vs_dsp_figures.pdf). Scores
(recall, specificity, precision, F1, balanced accuracy) are in
[`results/tables/scores_v2.md`](results/tables/scores_v2.md). Full results
and limits are in [`docs/results.md`](docs/results.md).

### Where each one wins

| | Better | Why |
|---|---|---|
| Music, singing, melodies | **ML, by far** | DSP's rule (a strong tone whose pitch slides within 300-1800 Hz) also fits melodies |
| Ambulance and police sirens | **Similar** | 25 vs 26 of 28 votes said siren |
| Indian traffic with horns | **Leans ML** | Same on the measured clip (0 of 28 votes each). On one nonstop-horn clip, played for about the same time to each, DSP gave 2 false alarms and ML none; one short run is not proof |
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

ML is not perfect: one flute piece fooled it (4 of 6 votes). The live tests used
a few clips from laptop speakers in one room, and neither detector was tested
on real ambulances on a road.

## How each firmware works

Both firmwares share the microphones, loudness gate, direction finding, vote,
screen and traffic lights (grey). Only the detector in the middle changes, and it
is chosen when the firmware is compiled.

### ML

The detector turns each 1.04 s block into a 64 x 13 table of MFCCs, a compact
description of the sound's spectrum over time. A small neural network, trained on
siren and non-siren clips, scores that table.

![ML firmware: two microphones, a loudness gate, MFCC features, an INT8 CNN with a 0.75 confidence check, then a 3-of-4 vote that drives the screen and traffic lights.](docs/diagrams/ml_path.svg)

Activation and normalisation steps inside the CNN are left out of the drawing.

### DSP

The detector has no trained weights. It scores each frame with three hand-written
measurements, and also requires the pitch to slide as a siren's does.

![DSP firmware: two microphones, a loudness gate, an FFT every 10 ms, three weighted measurements, a pitch-glide gate and on/off switch, then the same 3-of-4 vote.](docs/diagrams/dsp_path.svg)

`scripts/make_diagrams.py` draws both, reading the DSP settings from the firmware.

## Tech stack

| Part | Used |
|---|---|
| Board | ESP32-S3 (two cores, 16 MB flash, 8 MB PSRAM), run at 160 MHz |
| Microphones | 2 x INMP441, digital I2S |
| Screen | ST7735S 128 x 128 TFT, SPI |
| Firmware | C, with C++ for the TensorFlow Lite Micro bridge |
| Framework and build | ESP-IDF 6.0.1 with FreeRTOS, PlatformIO |
| FFT and cross-correlation, both firmwares | ESP-DSP 1.8.2 |
| Neural network, ML only | TensorFlow Lite Micro (esp-tflite-micro 1.3.7) with ESP-NN 1.2.5 |
| Model | 1D CNN from RescuePulse, INT8, 108 KB |
| PC tools and analysis | Python, NumPy, SciPy, TensorFlow, Matplotlib, pySerial |
| Tests | pytest, including checks of the firmware C code against Python |

## How it was tested

[`docs/how-we-tested.md`](docs/how-we-tested.md) gives every step for each
firmware:

1. The board's ML correctness check.
2. Speed and memory measured on the board.
3. Live sirens and traffic through the microphones.
4. The music test, with its protocol committed before recording.
5. A phone-filmed demo with sirens and dense horns.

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
PYTHONPATH=src python scripts/make_figures.py          # figures and scores
python -m pytest -q
pio run -e edgehax_esp32s3_pro_ml_perf -d firmware -t upload
python scripts/capture_device_log.py results/raw/device_ml.txt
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
docs/            results report, test guide, block diagrams
tests/           host tests (no network required)
```

## Demo videos

Phone recordings of the board reacting to a police siren, then to horns and
traffic:
[Google Drive folder](https://drive.google.com/drive/folders/1uYcaPZR4tnGDB2N3rXMwYVTZ7IS92oB6)

- **ML:** [`ML_Performance.mp4`](https://drive.google.com/file/d/1SPiuhguXAWly5WfFJ1CupJAZJL672GkT/view).
  It detects the siren and gives no false alarms on horns and traffic.
- **DSP:** [`DSP_Performance.mp4`](https://drive.google.com/file/d/1eAF-c2PcqJwoxKn0ZLnp-b0xfppa25gC/view).
  It detects the siren, then gives false alarms on horns at about 1:54 and 2:24.

Each firmware was filmed once, with partly different horn clips.

## License

Apache-2.0 (see `LICENSE`). Upstream RescuePulse artifacts are
Apache-2.0; see `reference/UPSTREAM.md` for attribution. Corpus audio
is used under its own licenses (primary dataset CC0) and is not
redistributed from this repo.
