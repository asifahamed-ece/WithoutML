"""Parsed RescuePulse (upstream) model configuration and MFCC tables.

Reads the pinned ``models/model_config.h`` (audio front-end defines,
train-set MFCC standardization stats, TFLite quantization parameters) and
``Rescue_Pulse_PIO/src/mel_tables.h`` (periodic Hamming window, Mel
filterbank, orthonormal DCT matrix) shipped in ``reference/assets/``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from .paths import UPSTREAM_DIR
except ImportError:  # pragma: no cover - direct module load fallback
    from withoutml.paths import UPSTREAM_DIR  # type: ignore[no-redef]

__all__ = [
    "UpstreamConfig",
    "load_upstream_config",
    "load_mel_tables",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_MEL_TABLES_PATH",
]

DEFAULT_CONFIG_PATH = UPSTREAM_DIR / "models" / "model_config.h"
DEFAULT_MEL_TABLES_PATH = (
    UPSTREAM_DIR / "Rescue_Pulse_PIO" / "src" / "mel_tables.h"
)


@dataclass
class UpstreamConfig:
    """On-device parity constants from upstream ``model_config.h``."""

    sr: int
    n_fft: int
    hop: int
    n_mfcc: int
    n_mels: int
    fmin: float
    fmax: float
    n_win: int
    pre_emph: float
    mu: np.ndarray
    std: np.ndarray
    in_scale: float
    in_zp: int
    out_scale: float
    out_zp: int


def _array_body(text: str, name: str) -> str:
    pattern = rf"\b{re.escape(name)}\b\s*\[[^\]]*\]\s*=\s*\{{(.*?)\}};"
    match = re.search(pattern, text, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"array {name!r} not found in header text")
    return match.group(1)


def _parse_float_array(text: str, name: str) -> np.ndarray:
    tokens = [t.strip() for t in _array_body(text, name).split(",") if t.strip()]
    return np.asarray([float(t.rstrip("fFlL")) for t in tokens], dtype=np.float64)


def _parse_define(text: str, name: str) -> str:
    match = re.search(rf"^\s*#define\s+{re.escape(name)}\s+(\S+)", text, re.MULTILINE)
    if match is None:
        raise ValueError(f"#define {name} not found in header text")
    return match.group(1)


def _number(token: str):
    token = token.rstrip("fFlL")
    try:
        return int(token, 0)
    except ValueError:
        return float(token)


def _parse_scalar(text: str, name: str) -> str:
    match = re.search(rf"\b{re.escape(name)}\b\s*=\s*([^;]+);", text)
    if match is None:
        raise ValueError(f"scalar {name!r} not found in header text")
    return match.group(1).strip()


def load_upstream_config(path: str | Path | None = None) -> UpstreamConfig:
    """Load and parse upstream ``model_config.h``.

    Args:
        path: Config header path. Defaults to
            ``UPSTREAM_DIR/models/model_config.h`` (pinned assets).

    Returns:
        Populated :class:`UpstreamConfig` with ``mu``/``std`` as float64
        ndarrays of length ``n_mfcc``.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    text = cfg_path.read_text(encoding="utf-8")

    mu = _parse_float_array(text, "g_mfcc_mu")
    std = _parse_float_array(text, "g_mfcc_std")
    n_mfcc = int(_number(_parse_define(text, "RP_N_MFCC")))
    if mu.shape != (n_mfcc,) or std.shape != (n_mfcc,):
        raise ValueError(
            f"g_mfcc_mu/g_mfcc_std must have length {n_mfcc}, "
            f"got {mu.shape} / {std.shape}"
        )

    return UpstreamConfig(
        sr=int(_number(_parse_define(text, "RP_SR"))),
        n_fft=int(_number(_parse_define(text, "RP_N_FFT"))),
        hop=int(_number(_parse_define(text, "RP_HOP"))),
        n_mfcc=n_mfcc,
        n_mels=int(_number(_parse_define(text, "RP_N_MELS"))),
        fmin=float(_number(_parse_define(text, "RP_FMIN"))),
        fmax=float(_number(_parse_define(text, "RP_FMAX"))),
        n_win=int(_number(_parse_define(text, "RP_N_WIN"))),
        pre_emph=float(_number(_parse_define(text, "RP_PRE_EMPH"))),
        mu=mu,
        std=std,
        in_scale=float(_parse_scalar(text, "g_in_scale").rstrip("fFlL")),
        in_zp=int(_parse_scalar(text, "g_in_zp").rstrip("uUlL"), 0),
        out_scale=float(_parse_scalar(text, "g_out_scale").rstrip("fFlL")),
        out_zp=int(_parse_scalar(text, "g_out_zp").rstrip("uUlL"), 0),
    )


def load_mel_tables(path: str | Path | None = None) -> dict[str, np.ndarray]:
    """Load upstream ``mel_tables.h`` MFCC tables.

    Args:
        path: Mel-tables header path. Defaults to
            ``UPSTREAM_DIR/Rescue_Pulse_PIO/src/mel_tables.h``.

    Returns:
        Dict with ``g_ham`` of shape ``(512,)``, ``g_mel_fb`` reshaped to
        ``(40, 257)``, and ``g_dct`` reshaped to ``(13, 40)`` (all float64).
    """
    tables_path = Path(path) if path is not None else DEFAULT_MEL_TABLES_PATH
    text = tables_path.read_text(encoding="utf-8")

    g_ham = _parse_float_array(text, "g_ham")
    g_mel_fb_flat = _parse_float_array(text, "g_mel_fb")
    g_dct_flat = _parse_float_array(text, "g_dct")

    if g_ham.shape != (512,):
        raise ValueError(f"g_ham must have 512 entries, got {g_ham.shape}")
    if g_mel_fb_flat.size != 40 * 257:
        raise ValueError(
            f"g_mel_fb must have {40 * 257} entries, got {g_mel_fb_flat.size}"
        )
    if g_dct_flat.size != 13 * 40:
        raise ValueError(
            f"g_dct must have {13 * 40} entries, got {g_dct_flat.size}"
        )

    return {
        "g_ham": g_ham,
        "g_mel_fb": g_mel_fb_flat.reshape(40, 257),
        "g_dct": g_dct_flat.reshape(13, 40),
    }
