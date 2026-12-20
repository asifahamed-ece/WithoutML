# Hardware Measurement Runbook

**Board:** ESP32-S3 N16R8 (as in RescuePulse)

## Capturing a Session

The firmware (to be implemented by another agent) will emit single-line serial records
prefixed with `RP_PERF`. Capture them with `pio device monitor` at 115200 baud.

### ML environment

```bash
pio device monitor -e edgehax_esp32s3_pro_ml > results/device_log_ml.txt
```

### DSP environment

```bash
pio device monitor -e edgehax_esp32s3_pro_dsp > results/device_log_dsp.txt
```

Logs are gitignored via the `*.log` rule in `.gitignore`; no log fixture is committed — `tests/test_parse_device_metrics.py` uses inline string fixtures instead.

### How to run the benchmark

1. Flash the appropriate PlatformIO env (`edgehax_esp32s3_pro_ml` or
   `edgehax_esp32s3_pro_dsp`).
2. Start the serial monitor **before** starting the device so the boot log is captured.
3. Play a siren clip into the mic (or line-in). 3-second clips are recommended.
4. Speak or play the clip until you have at least ~200 blocks recorded in **both**
   environments, e.g. `blocks > 200` each.
5. Stop the monitor (Ctrl+C).

A "good capture" has blocks from the same clip in both envs, with enough data points
for statistical analysis.

## Parsing

The parser script lives at `scripts/parse_device_metrics.py`:

```bash
# Parse a single log file, output JSON
python scripts/parse_device_metrics.py results/device_log_ml.txt --out results/device_metrics.json

# Parse both envs, output to stdout (pipe both logs into stdin)
cat results/device_log_ml.txt results/device_log_dsp.txt | python scripts/parse_device_metrics.py - --stdout

# Parse with strict mode (exit 2 on PENDING)
python scripts/parse_device_metrics.py results/device_log_ml.txt --strict
```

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

The `"Current status: PENDING (no board attached on 2026-12-20)"` line is intended for
the top of this runbook; update the date when a board becomes available.

## Power Measurement (optional, equipment required)

If available, measure current draw via an INA219 or USB meter while the device runs
the benchmark. Record the mean/max current and compute approximate power (V * I).
Label any such numbers separately from the CPU/RAM/flash metrics above; power
measurement is a distinct experiment and must not be mixed into the
`device_metrics.json` status field.

---

**Current status: PENDING (no board attached on 2026-12-20)**