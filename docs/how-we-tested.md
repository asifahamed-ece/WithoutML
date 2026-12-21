# How each firmware was tested

This file describes exactly how the ML firmware and the DSP firmware were
tested, so that every number in [results.md](results.md) can be reproduced or
checked. Both firmwares were always tested under the same conditions.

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

## Test 3: Final accuracy test on the PC (held-out audio)

**Purpose:** compare accuracy on many recordings that neither detector had
seen.

**Why on a PC:** 514 streams at three loudness levels would take hours to play
through a speaker. The PC runs the same decision logic as the firmware:

- ML uses the identical MFCC and quantised model. The board's self-check
  matches it with error 0.00000.
- DSP block decisions were checked against the compiled firmware C code
  (`tests/test_holdout.py`).
- The DSP vote was checked against `siren_vote.h` compiled with gcc.

**Audio:**

- 294 recordings from FSD50K and UrbanSound8K: sirens, car horns, traffic,
  engines, speech, music, church bells, birds, dogs and rain.
- 60 horn streams from HornBase: 10 scenes x 3 positions x 2 phones.
- All sources are listed in `corpus/holdout_v2_sources.csv`.

**Leakage check:**

1. Every recording was compared by waveform (normalised cross-correlation at
   4 kHz) with all recovered CNN training audio and all DSP tuning audio
   (sireNNet, Sci Data, ESC-50).
2. All 29 recordings that matched at 0.4 or above were removed.
3. Near-duplicates within the test set were grouped together.
4. The CNN's 646 Kaggle `mixed_sound_*` training clips could not be checked.

**Streams:** each test is a 20.8 s stream (20 blocks):

- **Siren streams:**
  - a traffic recording plays throughout;
  - the siren starts at 2 blocks plus a random 0 to 4.16 s;
  - the siren is mixed at 20, 10 and 0 dB above the traffic.
- **Horn streams:** honks every 1.5 to 4 s over background from the same
  recording.
- **Other sounds:** the recording looped to 20.8 s.
- **Loudness:** every stream is scaled to 0.05, 0.1 and 0.2 RMS. 0.1 is the
  main condition.

**Scoring** (`scripts/run_holdout.py`, `src/withoutml/holdout.py`):

- **Siren found:** the first siren decision comes within 10 s of the siren
  starting.
- **False alarm:** any siren decision in a non-siren stream, or before the
  siren starts.
- **Intervals:** 95% intervals come from resampling whole source recordings
  (2,000 resamples).

**Rules fixed in advance:**

- The test code and the source list were committed before the single scoring
  run.
- The "DSP with vote" and "ML without vote" columns were added after the first
  run. They reuse ML's existing vote and 0.75 gate, and nothing was tuned.

Command: `PYTHONPATH=src python scripts/run_holdout.py`.

## Test 4: Live sirens and traffic on the board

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

## Test 5: Music on the board (false alarms)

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

1. Same setup as Test 4.
2. Each song plays from 0:30 for 30 s at 1x, then again for 30 s at 2x speed.
   The order is the same for both firmwares, and DSP went first.
3. `scripts/log_serial_timed.py` stamps every serial line with the PC clock. The
   browser records each song's start and end on the same clock.
4. `scripts/score_music_test.py` counts a vote decision for a song only if its
   whole 4.16 s window lies inside that song.

**Exclusion:** the Krishna flute theme paused by itself after 7 s in the DSP 1x
run. That pair is excluded from the totals and shown as hatched in the figure.

Raw logs and play times are in `results/live/music_*`.

## Figures and scores

`PYTHONPATH=src python scripts/make_figures.py` rebuilds every figure in
`results/plots/v2/` and `results/tables/scores_v2.md`, using:

- the Test 3 results;
- the Test 4 and Test 5 logs in `results/live/`;
- the Test 2 numbers.

**Confusion matrices:**

- **PC:** counts streams. A siren stream is a true positive when the siren is
  found within 10 s; a non-siren stream is a false positive when it has any
  false alarm.
- **Live:** counts vote decisions. Siren clips are positives; traffic and music
  are negatives.

## What was not tested

- Real ambulances on a road.
- Distances beyond 15 cm and other rooms.
- Power use.
- Two-tone (hi-lo) sirens on the board.
