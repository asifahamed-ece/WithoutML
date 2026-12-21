# ML vs non-ML siren detection on ESP32-S3

RescuePulse's INT8 CNN against a hand-written DSP detector: same held-out audio
on a PC, and speed measured on the same ESP32-S3.

## Summary

Both detectors use the same rule: one decision per 1.04 s block, then a siren
needs 3 of 4 blocks to agree.

| With the same 3-of-4 vote | ML (CNN) | DSP | Better |
|---|---|---|---|
| Sirens detected within 10 s | 29% | 53% | DSP |
| Median delay, when detected | 4.6 s | 4.4 s | similar |
| Horn streams with a false alarm | 0% | 11% | ML |
| Traffic and engine streams with a false alarm | 0% | 6% | ML |

| Without any vote | ML (CNN) | DSP | Better |
|---|---|---|---|
| Sirens detected within 10 s | 52% | 70% | DSP |
| Median delay, when detected | 1.5 s | 1.4 s | similar |
| Horn streams with a false alarm | 9% | 32% | ML |
| Traffic and engine streams with a false alarm | 8% | 18% | ML |

| On the ESP32-S3 | ML (CNN) | DSP | Better |
|---|---|---|---|
| Time to process 1.04 s of audio | 330 ms | 145 ms | DSP |
| Load on one core at 160 MHz | 31.7% | 13.9% | DSP |
| Static RAM, whole firmware | 283.7 KB | 209.1 KB | DSP |
| Flash, whole firmware | 622 KB | 280 KB | DSP |

Under equal rules DSP finds more of these sirens and ML raises fewer false
alarms. On the board, music separates them most: DSP called 66% of music votes
a siren, ML 3%. The vote, not the detector, causes most of the delay. DSP with the vote
performs much like ML without it, at under half the processing time. Neither is
ready to control a traffic light alone.

## Accuracy on held-out audio (PC)

| Measure (level 0.1) | n | groups | ML, vote | DSP, vote | ML, no vote | DSP, no vote |
|---|---|---|---|---|---|---|
| Siren detected within 2.5 s | 240 | 73 | 0% (0-0) | 0% (0-1) | 42% (32-51) | 50% (40-60) |
| Siren detected within 5 s | 240 | 73 | 18% (12-24) | 35% (26-43) | 47% (37-56) | 62% (52-72) |
| Siren detected within 10 s | 240 | 73 | 29% (21-38) | 53% (43-64) | 52% (41-62) | 70% (60-79) |
| Siren detected at any time | 240 | 73 | 34% (25-43) | 60% (50-71) | 55% (44-66) | 73% (64-82) |
| Siren detected within 10 s, 20 dB SNR | 80 | 73 | 39% (28-49) | 56% (45-68) | 57% (46-68) | 71% (61-81) |
| Siren detected within 10 s, 10 dB SNR | 80 | 73 | 34% (23-44) | 57% (46-69) | 55% (44-66) | 75% (65-84) |
| Siren detected within 10 s, 0 dB SNR | 80 | 73 | 15% (8-23) | 46% (35-58) | 44% (33-54) | 62% (51-73) |
| False alarm before the siren | 240 | 73 | 0% (0-0) | 0% (0-0) | 0% (0-1) | 1% (0-3) |
| False alarm: bird | 10 | 10 | 0% (0-0) | 10% (0-30) | 0% (0-0) | 40% (10-70) |
| False alarm: church_bell | 10 | 10 | 0% (0-0) | 20% (0-50) | 10% (0-30) | 40% (10-70) |
| False alarm: dog | 10 | 8 | 0% (0-0) | 0% (0-0) | 0% (0-0) | 40% (11-70) |
| False alarm: engine | 40 | 38 | 0% (0-0) | 2% (0-8) | 8% (0-18) | 18% (7-29) |
| False alarm: horn | 77 | 60 | 0% (0-0) | 8% (1-15) | 5% (1-11) | 27% (17-39) |
| False alarm: hornbase | 60 | 10 | 0% (0-0) | 15% (2-30) | 13% (5-23) | 38% (13-63) |
| False alarm: music | 10 | 10 | 0% (0-0) | 20% (0-50) | 10% (0-30) | 30% (0-60) |
| False alarm: rain | 10 | 10 | 0% (0-0) | 10% (0-30) | 0% (0-0) | 30% (0-60) |
| False alarm: speech | 10 | 10 | 10% (0-30) | 20% (0-50) | 10% (0-30) | 50% (20-80) |
| False alarm: traffic | 37 | 33 | 0% (0-0) | 11% (3-21) | 8% (0-18) | 19% (8-32) |

### Effect of loudness

| Level (RMS) | Detector | Siren within 10 s | Horn false alarm | Traffic + engine false alarm | Median delay |
|---|---|---|---|---|---|
| 0.05 | ml | 23% (15-31) | 0% (0-0) | 0% (0-0) | 4.5 s |
| 0.05 | dsp-vote | 49% (39-60) | 5% (2-9) | 5% (1-10) | 4.3 s |
| 0.05 | ml-raw | 43% (34-53) | 4% (1-8) | 3% (0-6) | 1.7 s |
| 0.05 | dsp | 68% (57-77) | 27% (16-38) | 13% (6-21) | 1.7 s |
| 0.1 | ml | 29% (21-38) | 0% (0-0) | 0% (0-0) | 4.6 s |
| 0.1 | dsp-vote | 53% (43-64) | 11% (4-19) | 6% (1-12) | 4.4 s |
| 0.1 | ml-raw | 52% (41-62) | 9% (4-14) | 8% (3-14) | 1.5 s |
| 0.1 | dsp | 70% (60-79) | 32% (20-45) | 18% (10-27) | 1.4 s |
| 0.2 | ml | 41% (32-52) | 1% (0-2) | 5% (1-11) | 5.6 s |
| 0.2 | dsp-vote | 53% (43-64) | 13% (6-21) | 10% (4-18) | 5.0 s |
| 0.2 | ml-raw | 65% (55-75) | 23% (15-30) | 19% (11-29) | 1.6 s |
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
- **Added afterwards:** the first run compared ML with its vote against DSP
  without one. The "DSP, vote" and "ML, no vote" columns were added after seeing
  that result. They use the ML path's existing vote and 0.75 gate, with nothing
  tuned; the original columns did not change.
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

## Live test on the board

2026-12-21: YouTube clips played on a loop through laptop speakers about 15 cm
from the board, at the same volume for both builds. Each build heard the same
part of each clip: playback was offset by the difference in self-test time.
Both builds use the 3-of-4 vote.

| Clip | ML: votes saying siren | DSP: votes saying siren |
|---|---|---|
| [Indian ambulance siren](https://youtu.be/z26NLCIjyNs), 60 s | 13 of 14 | 14 of 14 |
| [Police siren](https://youtu.be/HKieGUH9pzg), 60 s | 12 of 14 | 12 of 14 |
| [Indian traffic with horns](https://youtu.be/9wbA9FVtWF4), 120 s | 0 of 28 | 0 of 28 |

Before the vote, 4 of 115 ML blocks and 11 of 115 DSP blocks called the traffic
a siren. Both first detected each siren about 4.3 s after listening began,
the earliest the vote allows. Live processing took 330 ms per block for ML and
about 150 ms for DSP. Siren levels were about 0.1 to 0.2 RMS against room noise
of 0.03 to 0.09. ML parity passed on the board before the run.

On these three clips the two detectors performed the same. That is too few
clips to separate them; the held-out test above is the larger comparison.

## Music false-alarm test on the board

2026-12-21, following [music-test-protocol.md](music-test-protocol.md), which
was committed before recording. There were 11 songs, each played from 0:30 for
30 s at normal speed and again at 2x. The setup matched the siren test above:
same speakers, volume and board position, and the same 3-of-4 vote for both
detectors. Raw logs and playback times are in `results/live/` (`music_*.txt` logs, `music_*_schedule.json`).

| | ML | DSP |
|---|---|---|
| Votes that called music a siren | **4 of 123 (3%)** | 90 of 136 (66%) |
| Song segments with at least one false alarm | **1 of 21** | 18 of 21 |
| Single 1.04 s blocks called siren | **38 of 605 (6%)** | 426 of 623 (68%) |

All 1x and 2x segments are counted except one pair. The Krishna flute theme
paused by itself after 7 s during the DSP 1x run, so that pair is left out of
the first two rows; the table below shows it anyway. The block row includes
every segment.

| Speed | Genre | Song | DSP false alarms | ML false alarms |
|---|---|---|---|---|
| 1x | NCS progressive house | Elektronomia - Energy | 6 of 6 | 0 of 6 |
| 1x | NCS progressive house | Jim Yosef - Firefly | 5 of 6 | 0 of 6 |
| 1x | first seen | Janji - Heroes Tonight | 5 of 7 | 0 of 6 |
| 1x | indian classical flute | Chaurasia flute | 1 of 7 | 0 of 3 |
| 1x | indian classical flute | Krishna theme flute | 1 of 6 | 4 of 6 |
| 1x | lofi hip hop | 1 A.M Study Session | 0 of 6 | 0 of 4 |
| 1x | lofi hip hop | Best of lofi 2021 | 1 of 6 | 0 of 6 |
| 1x | punjabi songs | For A Reason | 6 of 7 | 0 of 7 |
| 1x | punjabi songs | Straight Up | 7 of 7 | 0 of 6 |
| 1x | tamil songs | Aeroplane | 4 of 6 | 0 of 6 |
| 1x | tamil songs | Veezha Veera | 6 of 6 | 0 of 7 |
| 2x | NCS progressive house | Elektronomia - Energy | 7 of 7 | 0 of 6 |
| 2x | NCS progressive house | Jim Yosef - Firefly | 7 of 7 | 0 of 7 |
| 2x | first seen | Janji - Heroes Tonight | 6 of 7 | 0 of 6 |
| 2x | indian classical flute | Chaurasia flute | 2 of 6 | 0 of 6 |
| 2x | indian classical flute | Krishna theme flute | 5 of 6 | 4 of 7 |
| 2x | lofi hip hop | 1 A.M Study Session | 0 of 7 | 0 of 4 |
| 2x | lofi hip hop | Best of lofi 2021 | 0 of 7 | 0 of 6 |
| 2x | punjabi songs | For A Reason | 6 of 6 | 0 of 6 |
| 2x | punjabi songs | Straight Up | 6 of 6 | 0 of 6 |
| 2x | tamil songs | Aeroplane | 4 of 7 | 0 of 6 |
| 2x | tamil songs | Veezha Veera | 6 of 6 | 0 of 6 |
| 1x | **All** | | **42 of 70** | **4 of 63** |
| 2x | **All** | | **49 of 72** | **4 of 66** |

What it shows:

- **Music is where ML wins clearly.** DSP called siren on almost every song
  with a melody: electronic, Punjabi and Tamil songs, at both speeds. Its
  rule, a strong tone whose pitch slides in the siren band, also describes
  sung and synthesised melodies. The only songs DSP did not trip on were
  lofi beats.
- **ML is not immune.** Its only false alarms came from the Krishna flute theme
  (4 of 6 votes at 1x, 4 of 7 at 2x), where a sustained flute melody resembles
  a siren. DSP also failed on that song at 2x (5 of 6).
- The traffic controller acted on DSP's false alarms: it would have stopped
  traffic for music from a passing car.

## Earlier live check

One informal session on 2026-12-20: a phone played the clips near the two
INMP441 microphones, 120 s per recording, first with ML and then with DSP.

| | ML, vote | DSP, vote | ML, no vote | DSP, no vote |
|---|---|---|---|---|
| Siren recording: decisions that said siren | 16 of 18 | 7 of 17 | 75 of 87 | 52 of 93 |
| Horn and road noise: decisions that said siren | 0 of 23 | 0 of 24 | 5 of 104 | 6 of 106 |

The DSP vote was replayed from the recorded per-block decisions, because the
firmware gained its vote after this session. Processing took 330 ms per block
for ML and 131 ms for DSP.

Playback was by hand, so the two runs were not identical, and sirens were quiet,
with typical levels close to the 0.02 RMS gate. The road noise was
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
