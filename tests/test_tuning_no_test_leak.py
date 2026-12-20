"""Leakage guards for scripts/tune_dsp.py.

The tuner may only ever read rows whose ``split`` is ``dev``.  The
strongest offline proof is to put *test* rows in the manifest whose
audio paths do not exist: if the tuner tried to load them it would
raise, so a successful run proves they were never touched.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from withoutml.corpus import make_synthetic_siren
from withoutml.dsp_detector import DspConfig
from withoutml.paths import REPO_ROOT


def _write_wav(path: Path, pcm: np.ndarray, sr: int = 16000) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), pcm.astype(np.float32), sr, subtype="PCM_16")


def _make_manifest(tmp_path: Path) -> Path:
    """2 dev rows with real audio + 2 test rows with missing audio."""
    sr = 16000
    processed = tmp_path / "corpus" / "processed"
    siren = make_synthetic_siren("wail", 1.0, sr, np.random.default_rng(42))
    _write_wav(processed / "siren_dev.wav", siren, sr)
    noise = 0.1 * np.random.default_rng(7).standard_normal(sr)
    _write_wav(processed / "noise_dev.wav", noise, sr)

    rows = [
        {
            "item_id": "dev_siren",
            "label": 1,
            "mode": "clip",
            "split": "dev",
            "path": "siren_dev.wav",
            "onset_s": 0.0,
            "duration_s": 1.0,
            "snr_db": 10.0,
            "siren_type": "wail",
            "noise_type": None,
            "source_id": "dev_siren",
        },
        {
            "item_id": "dev_noise",
            "label": 0,
            "mode": "clip",
            "split": "dev",
            "path": "noise_dev.wav",
            "onset_s": 0.0,
            "duration_s": 1.0,
            "snr_db": None,
            "siren_type": None,
            "noise_type": "white",
            "source_id": "dev_noise",
        },
        # Test rows point at files that do not exist: touching them fails.
        {
            "item_id": "test_siren_MISSING_AUDIO",
            "label": 1,
            "mode": "clip",
            "split": "test",
            "path": "does_not_exist_siren.wav",
            "onset_s": 0.0,
            "duration_s": 1.0,
            "snr_db": 10.0,
            "siren_type": "wail",
            "noise_type": None,
            "source_id": "test_siren",
        },
        {
            "item_id": "test_noise_MISSING_AUDIO",
            "label": 0,
            "mode": "clip",
            "split": "test",
            "path": "does_not_exist_noise.wav",
            "onset_s": 0.0,
            "duration_s": 1.0,
            "snr_db": None,
            "siren_type": None,
            "noise_type": "white",
            "source_id": "test_noise",
        },
    ]
    manifest = tmp_path / "corpus" / "manifests" / "leak_check.jsonl"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return manifest


def test_tuner_refuses_test_split(tmp_path: Path) -> None:
    from scripts.tune_dsp import main

    with pytest.raises(SystemExit, match="refusing to tune on test"):
        main(
            [
                "--manifest",
                str(tmp_path / "whatever.jsonl"),
                "--split",
                "test",
                "--out",
                str(tmp_path / "out.json"),
            ]
        )
    assert not (tmp_path / "out.json").exists()


def test_tuner_never_reads_test_rows(tmp_path: Path) -> None:
    """Test rows with missing audio must not break a dev tuning run."""
    from scripts.tune_dsp import main

    manifest = _make_manifest(tmp_path)
    out = tmp_path / "params.json"
    rc = main(
        [
            "--manifest",
            str(manifest),
            "--split",
            "dev",
            "--out",
            str(out),
            "--quick",
        ]
    )
    assert rc == 0

    data = json.loads(out.read_text(encoding="utf-8"))
    meta = data["_meta"]

    assert meta["tuned_on"] == "dev"
    assert meta["n_items"] == 2, "tuner scored rows outside the dev split"
    assert meta["quick"] is True
    assert meta["dev_tp"] + meta["dev_fp"] + meta["dev_fn"] <= 2


def test_quick_grid_is_small() -> None:
    from scripts.tune_dsp import _build_param_grid

    quick = _build_param_grid(quick=True)
    full = _build_param_grid(quick=False)

    assert len(quick) <= 4
    assert len(quick) < len(full)
    assert len(full) < 3000
    for cand in full:
        # the steady-tone gate can never be disabled by tuning
        assert cand["min_glide_hz"] > 0.0
        assert DspConfig().conf_off < cand["conf_on"]


def test_tuned_config_is_valid_dspconfig() -> None:
    path = REPO_ROOT / "configs" / "dsp_params.json"
    if not path.exists():
        pytest.skip("tuned config not present")

    data = json.loads(path.read_text(encoding="utf-8"))
    cfg = DspConfig.from_dict(data)

    assert data["_meta"]["tuned_on"] == "dev"
    assert data["_meta"]["grid_size"] >= 1
    assert cfg.gate_steady_tones is True
    assert cfg.min_glide_hz > 0.0, "steady-tone gate must stay enabled in the frozen cfg"
    assert cfg.conf_off < cfg.conf_on
    assert cfg.frame_size == 512 and cfg.hop_size == 160 and cfg.sample_rate == 16000
    assert set(cfg.to_json()) == {
        k for k in data if not k.startswith("_")
    }
