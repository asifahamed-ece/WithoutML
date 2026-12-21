---
name: verify
description: Run WithoutML's full pre-PR verification (ruff, pytest, ML parity, DSP header drift check, both firmware builds) and report results honestly. Use before opening a PR or claiming a change is done.
---

Run from the repo root, in this order, and keep going after a failure so the report is complete:

1. `ruff format --check . && ruff check .`
2. `python -m pytest tests -q -rs`: record passed / failed / **skipped** counts and the skip reasons.
3. `PYTHONPATH=src python scripts/verify_ml_parity.py`: must print PASS (MFCC rel L2 < 0.01, class match).
   If upstream assets are missing, say so; do not run the fetch script unless the user asks.
4. `PYTHONPATH=src python scripts/gen_dsp_params_header.py --check`: must report up to date.
5. `pio run -e edgehax_esp32s3_pro_ml -d firmware` and `pio run -e edgehax_esp32s3_pro_dsp -d firmware`:
   record flash/RAM % from the output. Only run these when `firmware/` or `configs/dsp_params.json`
   changed on this branch (`git diff --name-only main...HEAD`), or when the user asks.

Report a table: step | result | key numbers. Skips and steps you didn't run go in their own rows,
never as passes. Do not fix anything unless the user asks; list the failures and stop.
