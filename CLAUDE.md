# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

## Corrections and additions to AGENTS.md

- The build block in AGENTS.md is stale. Use the README "Quick start" sequence:
  scripts need `PYTHONPATH=src`; corpus build needs `--include-public --public-only`;
  `run_benchmark.py` / `make_report.py` need `--manifest corpus/manifests/benchmark_v1.jsonl --split test`
  (benchmark also `--detector both|ml --out results/raw`); after tuning, run
  `PYTHONPATH=src python scripts/gen_dsp_params_header.py` and verify with `--check`.
- Environment: no venv. System `python` has a self-built TensorFlow installed globally; do not
  create a venv or `pip install tensorflow`. `pytest` works without `PYTHONPATH` (set in pyproject).
- Tests skip (not fail) when `reference/assets/`, corpus audio, or the tuned config is missing.
  A skip is not a pass: report skipped counts.
- Lint/format with ruff (config in `pyproject.toml`: line length 100, `E,F,I,UP,B`).
  Run `ruff format` and `ruff check` before committing.
- The ESP32-S3 is attached only when the user is home; ask before flashing. Record device
  metrics with `scripts/capture_device_log.py` (see `docs/hardware-measurement.md`); never fill
  on-device numbers with estimates. ML results need `Test: L2 ... (PASS)` in the board log.
- Git: work on a feature branch and open a PR with `gh`; do not commit directly to `main`.
