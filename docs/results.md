# ML vs non-ML siren detection on ESP32-S3

RescuePulse's INT8 CNN against a hand-written DSP detector: same held-out audio
on a PC, and speed measured on the same ESP32-S3.

## Summary

| | ML (CNN + 4-window vote) | DSP | Better |
|---|---|---|---|
| Sirens detected within 10 s | 29% | 70% | DSP |
| Median delay, when detected | 4.6 s | 1.4 s | DSP |
| Horn streams with a false alarm | 0% | 32% | ML |
| Traffic and engine streams with a false alarm | 0% | 18% | ML |
| Time to process 1.04 s of audio | 330 ms | 145 ms | DSP |
| Load on one core at 160 MHz | 31.7% | 13.9% | DSP |
| Static RAM, whole firmware | 283.7 KB | 209.1 KB | DSP |
| Flash, whole firmware | 622 KB | 280 KB | DSP |

ML rarely raises a false alarm but misses most of these sirens. DSP is faster,
smaller and finds more sirens, but false-alarms too often to control a traffic
light alone. Neither is ready for that job as it stands.

## Accuracy on held-out audio (PC)

| Measure (level 0.1) | n | groups | ML (4-window vote) | DSP |
|---|---|---|---|---|
| Siren detected within 2.5 s | 240 | 73 | 0% (0-0) | 50% (40-60) |
| Siren detected within 5 s | 240 | 73 | 18% (12-24) | 62% (52-72) |
| Siren detected within 10 s | 240 | 73 | 29% (21-38) | 70% (60-79) |
| Siren detected at any time | 240 | 73 | 34% (25-43) | 73% (64-82) |
| Siren detected within 10 s, 20 dB SNR | 80 | 73 | 39% (28-49) | 71% (61-81) |
| Siren detected within 10 s, 10 dB SNR | 80 | 73 | 34% (23-44) | 75% (65-84) |
| Siren detected within 10 s, 0 dB SNR | 80 | 73 | 15% (8-23) | 62% (51-73) |
| False alarm before the siren | 240 | 73 | 0% (0-0) | 1% (0-3) |
| False alarm: bird | 10 | 10 | 0% (0-0) | 40% (10-70) |
| False alarm: church_bell | 10 | 10 | 0% (0-0) | 40% (10-70) |
| False alarm: dog | 10 | 8 | 0% (0-0) | 40% (11-70) |
| False alarm: engine | 40 | 38 | 0% (0-0) | 18% (7-29) |
| False alarm: horn | 77 | 60 | 0% (0-0) | 27% (17-39) |
| False alarm: hornbase | 60 | 10 | 0% (0-0) | 38% (13-63) |
| False alarm: music | 10 | 10 | 0% (0-0) | 30% (0-60) |
| False alarm: rain | 10 | 10 | 0% (0-0) | 30% (0-60) |
| False alarm: speech | 10 | 10 | 10% (0-30) | 50% (20-80) |
| False alarm: traffic | 37 | 33 | 0% (0-0) | 19% (8-32) |

### Effect of loudness

| Level (RMS) | Detector | Siren within 10 s | Horn false alarm | Traffic + engine false alarm | Median delay |
|---|---|---|---|---|---|
| 0.05 | ml | 23% (15-31) | 0% (0-0) | 0% (0-0) | 4.5 s |
| 0.05 | dsp | 68% (57-77) | 27% (16-38) | 13% (6-21) | 1.7 s |
| 0.1 | ml | 29% (21-38) | 0% (0-0) | 0% (0-0) | 4.6 s |
| 0.1 | dsp | 70% (60-79) | 32% (20-45) | 18% (10-27) | 1.4 s |
| 0.2 | ml | 41% (32-52) | 1% (0-2) | 5% (1-11) | 5.6 s |
| 0.2 | dsp | 70% (60-79) | 34% (22-47) | 18% (10-27) | 1.3 s |

### How it was tested

- **Audio:** 294 FSD50K and UrbanSound8K recordings
  (`corpus/holdout_v2_sources.csv`) and 60 HornBase horn streams.
- **No known leakage:** recordings were compared by waveform with the sireNNet,
  Sci Data and ESC-50 audio behind the CNN's training set and the DSP tuning;
  29 possible matches were removed. The CNN's 646 `mixed_sound_*` training clips
  (a Kaggle set) were not checked, so some overlap is still possible.
- **Fixed in advance:** rules, thresholds and the recording list were committed
  before the single scoring run. The result must not be used for tuning.
- **Same decisions as the firmware:** both detectors decide once per 1.04 s
  block. DSP decisions are tested against the compiled firmware C code.

### Limits

- The sirens are worldwide and of mixed types, not Indian ambulances.
- Short sirens are looped, and siren mixes use recorded traffic.
- The smaller negative classes have only 10 recordings each.
- HornBase has 10 recording scenes, so its interval is wide.
- The DSP detector needs a gliding pitch, so it misses two-tone (hi-lo) sirens.

## Speed on the ESP32-S3

100 blocks of stored audio per detector, 160 MHz, `-Og` build, no microphones:

| | ML | DSP |
|---|---|---|
| Mean per 1.04 s block | 330.2 ms | 144.7 ms |
| 95th percentile | 330.3 ms | 145.1 ms |
| Maximum | 330.6 ms | 146.0 ms |
| Load on one core | 31.7% | 13.9% |

DSP is 2.3 times faster. ML also uses a 200 KB tensor arena in external PSRAM.
Both load figures cover the detector only, not capture, display or direction
finding. Raw figures: `results/device_metrics.json`.

The board passes ML parity: MFCC error 0.00000 on both stored clips, and siren
confidence 0.94 as on the PC. It failed at first (error 0.337, confidence 0.66)
because upstream's FFT buffer is not aligned for the S3's SIMD instructions.
Upstream RescuePulse has the same source line, so its builds may be affected,
depending on where the linker places the buffer.

## Live microphone check

One informal session on 2026-12-20: a phone played the clips near the two
INMP441 microphones, 120 s per recording, first with ML and then with DSP.

| | ML | DSP |
|---|---|---|
| Siren recording: decisions that said siren | 16 of 18 | 52 of 93 |
| Siren recording: 10 s periods with a detection | 10 of 12 | 12 of 12 |
| First detection after listening began | 6.5 s | 4.2 s |
| Horn and road noise: decisions that said siren | 0 of 23 | 6 of 106 |
| Mean time per block, live audio | 330 ms | 131 ms |

ML decides once per four blocks and DSP once per block, so the decision counts
cannot be compared directly. First-detection times include the delay in
pressing play. Playback was by hand, so the two runs were not identical; sirens
were quiet, with typical levels close to the 0.02 RMS gate. The road noise was
<https://youtu.be/9wbA9FVtWF4>, after a few short horn clips. This shows that
both builds work end to end; it is too small to estimate accuracy.

## Not measured yet

Real ambulances on a road, and power use.

## Reproduce

```bash
PYTHONPATH=src python scripts/run_holdout.py
```

The audio is not redistributed. For the board, see
[hardware-measurement.md](hardware-measurement.md). The older benchmark is in
[results_v1.md](results_v1.md).
