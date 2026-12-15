"""Node labels of a ``.d`` file."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pycanha as pc
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path


def test_labels_are_kept_per_file(tmp_path: Path) -> None:
    first = tmp_path / "first.d"
    first.write_text(
        "$MODEL A\n$NODES\nD1 = 'PANEL:TOP', T = 20.0;\nB9 = 'SPACE', T = -270.0;\n"
        "D4, 15.0, 3.0;\n$ENDMODEL A\n",
        encoding="utf-8",
    )
    second = tmp_path / "second.d"
    second.write_text("$MODEL B\n$NODES\nD7 = 'OTHER', T = 1.0;\n$ENDMODEL B\n", encoding="utf-8")
    reader = ESATANReader(pc.ThermalModel("labels"))
    reader.parse_analysis_file(first)
    assert reader.node_labels == {1: "PANEL:TOP", 9: "SPACE"}
    reader.parse_analysis_file(second)
    assert reader.node_labels == {7: "OTHER"}
