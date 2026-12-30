"""The orbit times of a products file against the mission of its radiative case."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from pycanha.io.esatan.cases import products, read_esatan_erk

if TYPE_CHECKING:
    from pathlib import Path


def test_a_mission_that_cannot_be_built_leaves_the_orbit_unchecked(tmp_path: Path) -> None:
    path = tmp_path / "mission.erk"
    path.write_text(
        "BEGIN_MODEL M\nRADIATIVE_CASE A;\n"
        'DEFINE_MISSION(radiative_case = A, position_method = "TIME_GAP");\nEND_MODEL\n',
        encoding="utf-8",
    )
    result = read_esatan_erk(path, on_diagnostic=lambda _: None)
    differences: list[object] = []
    unchecked: list[str] = []
    products._check_orbit(
        result.session.radiative_case("A"),
        SimpleNamespace(arrays={"ORBTIM": np.array([0.0, 60.0])}),
        None,
        lambda *difference: differences.append(difference),
        unchecked.append,
    )
    assert not differences
    (said,) = unchecked
    assert "the mission is not built" in said
