"""A capacitance override defined in a geometry file is kept as a record, for the cases."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pycanha.io.esatan.cases import read_erg_session

if TYPE_CHECKING:
    from pathlib import Path

_MODEL = """BEGIN_MODEL M
CAPACITANCE_OVERRIDE heavy;
heavy = DEFINE_CAPACITANCE_OVERRIDE(element_list = {"p", "q:face2"}, distribution = "by factors",
    factors = {0.25, 0.75}, value = 50.0);
CAPACITANCE_OVERRIDE light = DEFINE_CAPACITANCE_OVERRIDE(element_list = {"q"},
    distribution = "volume weighted", value = 5.0);
END_MODEL
"""


def test_an_override_keeps_its_elements_and_values(tmp_path: Path) -> None:
    path = tmp_path / "m.erg"
    path.write_text(_MODEL, encoding="utf-8")
    session, diagnostics = read_erg_session(path, on_diagnostic=lambda _: None)
    assert session.deferred is not None
    heavy, light = session.deferred.capacitance_overrides
    assert (heavy.name, heavy.elements) == ("heavy", ("p", "q:face2"))
    assert heavy.arguments["factors"] == (0.25, 0.75)
    assert heavy.arguments["value"] == 50.0
    assert (light.name, light.elements, light.line) == ("light", ("q",), 5)
    assert session.symbols["heavy"] == "CAPACITANCE_OVERRIDE"
    (report,) = [d for d in diagnostics.items if d.code == "ERG_NOT_IMPLEMENTED"]
    assert "2 capacitance overrides read but not applied" in report.message
    assert "ERG_UNRESOLVED_VALUE" not in diagnostics.codes()
