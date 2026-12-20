# Held-out comparison v2

Percent of streams, with 95% intervals from resampling source groups.
Streams are 20.8 s; decisions are taken at 1.04 s block ends, as on the device.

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
