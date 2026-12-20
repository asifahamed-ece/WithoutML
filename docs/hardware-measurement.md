# Hardware Measurement Runbook

**Board:** ESP32-S3 N16R8 (as in RescuePulse)

## Speed test (USB only)

The `_perf` builds time 100 stored audio blocks at startup, so no microphones
or display are needed. The recorder resets the board and stops by itself.

```bash
pio run -e edgehax_esp32s3_pro_ml_perf -d firmware -t upload
python scripts/capture_device_log.py results/raw/device_ml.txt
pio run -e edgehax_esp32s3_pro_dsp_perf -d firmware -t upload
python scripts/capture_device_log.py results/raw/device_dsp.txt
cat results/raw/device_ml.txt results/raw/device_dsp.txt \
  | python scripts/parse_device_metrics.py - --out results/device_metrics.json
```

`grep "Test: L2" results/raw/device_ml.txt` must show `PASS` twice. If not, the
board's MFCCs are wrong and the ML results are invalid.

With microphones connected, add `--seconds 60` to record live audio. Wait for
`PLAY THE SOUND NOW`: the board does not listen during its self-test.

### Expected fields in `results/device_metrics.json`

```json
{
  "status": "ok" | "PENDING",
  "reason": "string (empty when status ok)",
  "boot_ml": { "free_heap": int, "min_free_heap": int, "stack_main": int, "reset_reason": "string" },
  "boot_dsp": { "free_heap": int, "min_free_heap": int, "stack_main": int, "reset_reason": "string" },
  "blocks_ml": {
    "count": int,
    "mean_us": float, "median_us": float, "p95_us": float, "max_us": float,
    "mean_ms": float, "median_ms": float, "p95_ms": float, "max_ms": float,
    "mean_cycles": int, "median_cycles": int, "p95_cycles": int, "max_cycles": int,
    "kind_counts": { "ml_block": int, "dsp_frame": int }
  },
  "blocks_dsp": { same fields as blocks_ml },
  "fft_ml": { "count": int, "mean_us": float, "p95_us": float, "max_us": float, ...ms, ...cycles },
  "fft_dsp": { same structure },
  "flash_ml": { "app_bytes": int, "free_bytes": int } | null,
  "flash_dsp": { "app_bytes": int, "free_bytes": int } | null,
  "done_ml": { "blocks": int, "mean_us": float, "p95_us": float, "max_us": float, ...ms, ...cycles } | null,
  "done_dsp": { same structure } | null
}
```

When no board is attached, the file contains:

```json
{ "status": "PENDING", "reason": "no board attached on 2026-12-20" }
```

The status line at the end of this runbook says what has been measured.

## Power Measurement (optional, equipment required)

If available, measure current draw via an INA219 or USB meter while the device runs
the benchmark. Record the mean/max current and compute approximate power (V * I).
Label any such numbers separately from the CPU/RAM/flash metrics above; power
measurement is a distinct experiment and must not be mixed into the
`device_metrics.json` status field.

---

**Current status: speed test and a short live check done on 2026-12-20; power not measured.**