# How each firmware was tested

This file describes exactly how the ML firmware and the DSP firmware were
tested, so that every number in [results.md](results.md) can be reproduced or
checked. All results come from the ESP32-S3. Both firmwares were always tested under the same conditions.

## The two firmwares

Both are built from the same PlatformIO project (`firmware/`). The project is
copied from RescuePulse at a pinned commit, and one compile-time switch selects
the detector. Audio capture, direction finding, the traffic controller and the
display are shared.

| | ML firmware | DSP firmware |
|---|---|---|
| Detector | RescuePulse INT8 CNN, TFLite Micro | Hand-written DSP, no trained weights |
| Features | 64x13 MFCC per 1.04 s block | 512-point FFT every 10 ms: harmonic comb, pitch tracking, pitch-glide gate |
| Per-block decision | Siren if CNN confidence >= 0.75 | Siren if the DSP state machine was on in the block |
| Final decision | 3 of 4 blocks say siren | 3 of 4 blocks say siren (same rule, `firmware/src/siren_vote.h`) |
| Loudness gate | Blocks below 0.02 RMS are skipped and reset the vote | Same |
| Normal build | `edgehax_esp32s3_pro_ml` | `edgehax_esp32s3_pro_dsp` |
| Timing build | `edgehax_esp32s3_pro_ml_perf` | `edgehax_esp32s3_pro_dsp_perf` |

The timing builds add only `-DRP_PERF`, which prints one `RP_PERF` line per block
with its processing time and decision. All results on the board come from the
timing builds.

**Board:** ESP32-S3 (16 MB flash, 8 MB PSRAM) at 160 MHz, ESP-IDF 6.0.1,
`-Og` build. Two INMP441 microphones share one I2S bus (BCLK GPIO 15, WS GPIO 16,
SD GPIO 17; left mic L/R to GND, right mic L/R to 3.3 V). Each detector listens
to whichever mic is louder in the block.

**DSP thresholds** were tuned once, on development audio only: Sci Data dev
split and ESC-50. They were then frozen in `configs/dsp_params.json` and
compiled into `firmware/src/dsp_params.h`. Nothing was tuned on any test below.
The ML model and its constants are RescuePulse's, unchanged.

## Test 1: Correctness check on the board

**Purpose:** prove that the ML firmware computes the same features as the PC
before any ML result is trusted.

At every start-up, the ML firmware runs the two RescuePulse test clips (one
siren, one noise) through its MFCC code and the CNN. It then compares the
result with reference values computed in Python:

```text
Siren Test: L2 Error = 0.00000 (PASS)
Noise Test: L2 Error = 0.00000 (PASS)
```

The limit is an error below 0.01, plus the expected class for each clip. The
first run on the board failed with an error of 0.337: the FFT buffer was not
16-byte aligned for the ESP32-S3's vector instructions. After the fix
(`firmware/src/mfcc.c`), every ML run in this report passed. Each live ML log
was checked for these two PASS lines.

## Test 2: Speed and memory on the board

**Purpose:** measure what each detector costs on the chip.

1. Flash the timing build:
   `pio run -e edgehax_esp32s3_pro_<ml|dsp>_perf -d firmware -t upload`.
2. Record with `python scripts/capture_device_log.py results/raw/device_<ml|dsp>.txt`.
   This resets the board and records until the benchmark finishes.
3. At start-up, before any other task runs, the firmware processes 100 stored
   blocks of 1.04 s, alternating between the siren clip and the noise clip. It
   times each block with `esp_timer` and prints the free memory once.
4. `scripts/parse_device_metrics.py` turns the logs into
   `results/device_metrics.json`. Core load is mean time per block divided by
   1.04 s.

No microphones are needed. Flash and static RAM come from the PlatformIO size
report of the normal builds.

## Test 3: Live sirens and traffic on the board

**Purpose:** check that both firmwares work end to end with real microphones.

**Setup:**

- Laptop speakers about 15 cm from the board.
- System volume 142%, YouTube volume 100%.
- Room noise was 0.03 to 0.09 RMS. The sirens measured 0.1 to 0.2 RMS at the
  board.

**Clips**, played from the laptop browser in a loop:

| Clip | Length recorded |
|---|---|
| [Indian ambulance siren](https://youtu.be/z26NLCIjyNs) | 60 s |
| [Police siren](https://youtu.be/HKieGUH9pzg) | 60 s |
| [Indian traffic with horns](https://youtu.be/9wbA9FVtWF4) | 120 s |

**Procedure:**

1. Flash the DSP timing build, start the clip on a loop, then run
   `python scripts/capture_device_log.py results/raw/fair_dsp_<clip>.txt --seconds <60|120>`.
2. Flash the ML timing build and repeat with the same clips.
3. The ML self-test takes about 19 s longer, so each clip was started 14 s
   before its end. Both firmwares therefore heard the same part of every clip.
4. Count the vote decisions: `SIREN DETECTED` versus `Background Noise` lines.

Raw logs are in `results/live/fair_*.txt`.

## Test 4: Music on the board (false alarms)

**Purpose:** measure how often each detector mistakes music for a siren.

The full protocol is [music-test-protocol.md](music-test-protocol.md). It was
committed before recording.

**Songs:**

- The first two results for each of five YouTube searches: NCS progressive
  house, Punjabi, Indian classical flute, Tamil and lofi hip hop.
- Plus "Janji - Heroes Tonight", where the first DSP false alarm was seen.
- 11 songs in total. Hindi songs were removed at the user's request before the
  scored run.

**Procedure:**

1. Same setup as Test 3.
2. Each song plays from 0:30 for 30 s at 1x, then again for 30 s at 2x speed.
   The order is the same for both firmwares, and DSP went first.
3. `scripts/log_serial_timed.py` stamps every serial line with the PC clock. The
   browser records each song's start and end on the same clock.
4. `scripts/score_music_test.py` counts a vote decision for a song only if its
   whole 4.16 s window lies inside that song.

**Exclusion:** the Krishna flute theme paused by itself after 7 s in the DSP 1x
run. That pair is excluded from the totals and shown as hatched in the figure.

Raw logs and play times are in `results/live/music_*`.

## Test 5: Video demo with sirens and dense horns

**Purpose:** show both firmwares working, and try heavier honking than Test 3.

1. Flash one build. A second phone, held near the board, plays police sirens,
   then horn and traffic clips.
2. Film the board and its TFT screen in one take. DSP was filmed first, then ML.
3. Read the decisions from the video: the screen shows `SIREN` or `NO SIREN` and
   updates about every 4 s. The start-up screen shows which build is running.

Clip order, volume and phone position were not controlled, and only the "Non Stop
Traffic Sound" clip was confirmed in both horn sections. These results are
reported separately and are not in the scores or figures.

## Figures and scores

`PYTHONPATH=src python scripts/make_figures.py` rebuilds every figure in
`results/plots/v2/` and `results/tables/scores_v2.md` from the Test 3 and Test 4
logs in `results/live/` and the Test 2 numbers.

**Confusion matrices** count vote decisions. Decisions while the ambulance and
police clips played are actual sirens; decisions while Indian traffic or music
played are actual non-sirens.

## What was not tested

- Real ambulances on a road.
- Distances beyond 15 cm and other rooms.
- Power use.
- Two-tone (hi-lo) sirens on the board.
