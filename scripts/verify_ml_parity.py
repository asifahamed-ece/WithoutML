"""Verify host ML parity against the pinned upstream test vectors.

For each committed vector (siren/noise) this checks:

* MFCC relative L2 error ``||a-b||/||b|| < 0.01`` against
  ``tv_<name>_mfcc`` in upstream ``test_vectors.h``
* (when TensorFlow is available) the TFLite predicted class against
  ``TV_<NAME>_CLASS``

Prints PASS/FAIL per vector and exits 0 only if every non-skipped check
passes (a missing TensorFlow install is reported as SKIP for the
prediction check only; MFCC parity is the primary bar).

Usage::

    PYTHONPATH=src python scripts/verify_ml_parity.py
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from withoutml.ml_detector import MlDetector, extract_mfcc_block  # noqa: E402
from withoutml.paths import UPSTREAM_DIR  # noqa: E402
from withoutml.upstream_config import load_upstream_config  # noqa: E402

TEST_VECTORS_PATH = (
    UPSTREAM_DIR / "Rescue_Pulse_PIO" / "src" / "test_vectors.h"
)


def _load_parse_helper():
    """Load scripts/parse_c_header_array.py as a module."""
    path = Path(__file__).resolve().parent / "parse_c_header_array.py"
    spec = importlib.util.spec_from_file_location("parse_c_header_array", path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"cannot load parse helper from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _define_int(text: str, name: str) -> int:
    match = re.search(rf"#define\s+{name}\s+(-?\d+)", text)
    if match is None:
        raise ValueError(f"#define {name} not found in test vectors")
    return int(match.group(1))


def main() -> int:
    parse = _load_parse_helper()
    failures: list[str] = []

    if not TEST_VECTORS_PATH.is_file():
        print(f"FAIL: test vectors not found at {TEST_VECTORS_PATH}")
        print("OVERALL: FAIL")
        return 1

    cfg = load_upstream_config()
    print(
        "config: "
        f"sr={cfg.sr} n_fft={cfg.n_fft} hop={cfg.hop} n_mfcc={cfg.n_mfcc} "
        f"n_mels={cfg.n_mels} n_win={cfg.n_win} pre_emph={cfg.pre_emph} "
        f"in_scale={cfg.in_scale!r} in_zp={cfg.in_zp} "
        f"out_scale={cfg.out_scale!r} out_zp={cfg.out_zp}"
    )

    text = TEST_VECTORS_PATH.read_text(encoding="utf-8")

    detector = None
    detector_error: Exception | None = None
    try:
        detector = MlDetector(config=cfg)
    except Exception as exc:  # tensorflow missing etc. -> SKIP prediction
        detector_error = exc
        print(f"tensorflow/TFLite unavailable, prediction checks SKIP: {exc}")

    vectors = [
        ("siren", "TV_SIREN_CLASS"),
        ("noise", "TV_NOISE_CLASS"),
    ]
    for label, define_name in vectors:
        pcm = parse.parse_int_array(text, f"tv_{label}_pcm", np.int16)
        ref_mfcc = parse.parse_float_array(
            text, f"tv_{label}_mfcc"
        ).reshape(64, 13)
        expected = _define_int(text, define_name)

        mfcc = extract_mfcc_block(pcm, cfg=cfg)
        rel_l2 = float(
            np.linalg.norm(mfcc - ref_mfcc) / np.linalg.norm(ref_mfcc)
        )
        mfcc_ok = rel_l2 < 0.01
        print(
            f"{label}: MFCC rel L2 = {rel_l2:.6g} (< 0.01) "
            f"{'PASS' if mfcc_ok else 'FAIL'}"
        )
        if not mfcc_ok:
            failures.append(f"{label} MFCC rel L2 {rel_l2:.6g} >= 0.01")

        if detector is None:
            print(f"{label}: prediction SKIP (tensorflow unavailable)")
            continue
        pred, probs, confidence = detector.score_block(pcm)
        pred_ok = pred == expected
        print(
            f"{label}: predicted={pred} expected={expected} "
            f"probs=[{probs[0]:.6g}, {probs[1]:.6g}] "
            f"confidence={confidence:.6g} {'PASS' if pred_ok else 'FAIL'}"
        )
        if not pred_ok:
            failures.append(
                f"{label} predicted {pred} != expected {expected}"
            )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        print("OVERALL: FAIL")
        return 1
    if detector is None:
        print(f"OVERALL: PASS (prediction checks skipped: {detector_error})")
    else:
        print("OVERALL: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
