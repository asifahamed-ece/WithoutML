"""Parse numeric arrays out of C header files.

Handles multi-line initializer lists, scientific notation, ``f``/``F``
float suffixes, hex integer literals, and trailing commas.

Usable as a library (``parse_float_array`` / ``parse_int_array``) or as a
small CLI::

    python scripts/parse_c_header_array.py FILE.h NAME [--dtype float]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

__all__ = ["parse_float_array", "parse_int_array"]


def _array_body(text: str, name: str) -> str:
    """Return the brace-delimited initializer body for ``name``."""
    pattern = rf"\b{re.escape(name)}\b\s*\[[^\]]*\]\s*=\s*\{{(.*?)\}};"
    match = re.search(pattern, text, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"array {name!r} not found in header text")
    return match.group(1)


def _tokens(body: str) -> list[str]:
    """Split an initializer body on commas, dropping empty tokens."""
    return [tok.strip() for tok in body.split(",") if tok.strip()]


def parse_float_array(text: str, name: str, dtype=np.float64) -> np.ndarray:
    """Parse the named C float array in ``text`` into an ndarray.

    Args:
        text: Full header-file text.
        name: Array identifier, e.g. ``"g_ham"``.
        dtype: Element dtype of the result (default ``float64``).

    Raises:
        ValueError: If the array is not present in ``text``.
    """
    values: list[float] = []
    for tok in _tokens(_array_body(text, name)):
        # Strip C float suffixes (``1.23f``, ``1.23L``) but leave a bare
        # exponent/sign intact; ``float()`` handles scientific notation.
        values.append(float(tok.rstrip("fFlL")))
    return np.asarray(values, dtype=dtype)


def parse_int_array(text: str, name: str, dtype=np.int64) -> np.ndarray:
    """Parse the named C integer array in ``text`` into an ndarray.

    Decimal and ``0x`` hex literals are accepted, as are ``u``/``l``
    suffixes.

    Args:
        text: Full header-file text.
        name: Array identifier, e.g. ``"tv_siren_pcm"``.
        dtype: Element dtype of the result (default ``int64``).

    Raises:
        ValueError: If the array is not present in ``text``.
    """
    values: list[int] = []
    for tok in _tokens(_array_body(text, name)):
        values.append(int(tok.rstrip("uUlL"), 0))
    return np.asarray(values, dtype=dtype)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="C header file to parse")
    parser.add_argument("name", help="array name to extract")
    parser.add_argument(
        "--dtype",
        default="float",
        help="element dtype: 'float' (float64) or a numpy dtype such as 'int16'",
    )
    args = parser.parse_args(argv)

    text = args.file.read_text(encoding="utf-8")
    if args.dtype == "float":
        arr = parse_float_array(text, args.name)
    else:
        arr = parse_int_array(text, args.name, dtype=np.dtype(args.dtype))
    print(f"{args.name}: shape={arr.shape} dtype={arr.dtype}")
    if arr.size:
        head = ", ".join(repr(v) for v in arr.ravel()[:5])
        tail = ", ".join(repr(v) for v in arr.ravel()[-5:])
        print(f"  first: {head}")
        print(f"  last:  {tail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
