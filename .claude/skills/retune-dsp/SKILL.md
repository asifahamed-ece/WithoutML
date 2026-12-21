---
name: retune-dsp
description: Re-tune the DSP detector on the dev split, regenerate firmware/src/dsp_params.h, and check for drift and leakage.
disable-model-invocation: true
---

Re-tune the non-ML DSP detector. Extra args from the user: $ARGUMENTS (e.g. `--quick`).

Rules: tune on `--split dev` only. Never pass `--split test`, never read test-split metrics
to choose parameters, and never hand-edit `configs/dsp_params.json` or `firmware/src/dsp_params.h`.

1. Confirm `corpus/manifests/benchmark_v1.jsonl` and `corpus/processed/` exist. If they don't,
   stop and point to the corpus build steps in README "Quick start".
2. Record the current dev F1 from `configs/dsp_params.json` (if present) for comparison.
3. `PYTHONPATH=src python scripts/tune_dsp.py --manifest corpus/manifests/benchmark_v1.jsonl --manifest corpus/manifests/esc50_dev.jsonl --split dev --out configs/dsp_params.json $ARGUMENTS`
4. `PYTHONPATH=src python scripts/gen_dsp_params_header.py`, then the same script with `--check`.
5. `python -m pytest -q tests/test_tuning_no_test_leak.py tests/test_dsp_param_header.py tests/test_dsp_temporal.py`
6. `pio run -e edgehax_esp32s3_pro_dsp -d firmware`

Report the old vs new dev F1, which parameters changed, and the test/build results. Do not run
the test-split benchmark or update `docs/results.md`; that is a separate, deliberate step.
Do not commit; leave the diff for the user to review.
