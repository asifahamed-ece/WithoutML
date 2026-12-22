"""The README block diagrams must match the firmware settings they describe."""

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_committed_diagrams_are_up_to_date(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "make_diagrams", REPO / "scripts" / "make_diagrams.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    committed = module.OUT
    module.OUT = tmp_path
    module.main()
    for name in ("ml_path.svg", "dsp_path.svg"):
        assert (tmp_path / name).read_text() == (committed / name).read_text(), (
            f"{name} is stale: run python scripts/make_diagrams.py"
        )
