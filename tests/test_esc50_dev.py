"""Leakage rules of the ESC-50 dev builder (offline)."""

from __future__ import annotations

from corpus.build_esc50_dev import select_rows


def _row(filename: str, category: str, src: str) -> dict:
    return {"filename": filename, "category": category, "src_file": src}


def test_renamed_training_files_and_their_sources_are_excluded() -> None:
    rows = [
        _row("1-111-A-42.wav", "siren", "111"),
        _row("1-222-A-43.wav", "car_horn", "222"),
        _row("1-222-B-43.wav", "car_horn", "222"),  # same recording, other take
        _row("1-333-A-0.wav", "dog", "333"),
    ]
    kept = select_rows(rows, frozenset({"1_222_A_43.wav"}))
    assert [r["filename"] for r in kept] == ["1-111-A-42.wav"]
