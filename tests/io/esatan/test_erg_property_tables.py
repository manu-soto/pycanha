"""A bulk triple that takes a DEFINE_PROPERTY table over the temperature.

The table's temperatures are in degrees Celsius; the material names it, the
model holds it in kelvin, and the build reads it linear inside and held at its
end values outside.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pycanha_core as pcc
import pytest

import pycanha as pc

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector

pytestmark = pytest.mark.skipif(
    not hasattr(pcc.gmm.BulkMaterial, "conductivity_table"),
    reason="this core's bulk materials name no table",
)

_TABLES = (
    "REAL k_d[2, 2] = {-40.0, 100.0, 60.0, 300.0};\nPROPERTY k_t;\n"
    'k_t = DEFINE_PROPERTY(data = k_d, dependence = "TEMPERATURE");\n'
    "REAL c_d[2, 2] = {0.0, 500.0, 100.0, 700.0};\nPROPERTY c_t;\n"
    'c_t = DEFINE_PROPERTY(data = c_d, dependence = "TEMPERATURE");\n'
)


def read(tmp_path: Path, body: str) -> tuple[pc.ThermalModel, DiagnosticCollector]:
    path = tmp_path / "model.erg"
    path.write_text(
        f"BEGIN_MODEL M\n{_TABLES}{body}\n"
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 0.4, ymax = 0.1, nodes1 = 2, "
        "nbase1 = 1, nbase2 = 1, bulk = B, thick = 0.002);\nM = P;\nEND_MODEL\n",
        encoding="utf-8",
    )
    model = pc.ThermalModel("M")
    return model, model.gmm.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)


def build_at(model: pc.ThermalModel, celsius: float) -> None:
    options = pc.conduction.TmmBuildOptions()
    options.initial_temperature = celsius + 273.15
    model.build_tmm_from_gmm(options)


def test_a_conductivity_table_is_taken_and_read_in_celsius(tmp_path: Path) -> None:
    model, diagnostics = read(tmp_path, "BULK B = [2000.0, 800.0, k_t];\n")
    (material,) = {
        item.thermal_mesh.side1_material
        for item in model.gmm.children_recursive()
        if isinstance(item, pcc.gmm.GeometryItem) and item.name == "P"
    }
    assert material.conductivity_table == "k_t"
    temperatures, values = model.gmm.temperature_tables["k_t"]
    assert temperatures == pytest.approx((233.15, 333.15))
    assert values == pytest.approx((100.0, 300.0))
    # A table read is held; one no bulk takes has nothing to apply.
    assert not {"ERG_UNRESOLVED_VALUE", "ERG_UNKNOWN_BULK", "ERG_NOT_IMPLEMENTED"} & (
        diagnostics.codes()
    )
    assert set(model.gmm.temperature_tables) == {"k_t"}
    # At 10 degC the table gives 200: the link of two 0.2 x 0.1 cells of 2 mm.
    build_at(model, 10.0)
    gl = model.tmm.conductive_couplings.get_coupling_value(1, 2)
    assert gl == pytest.approx(200.0 * 0.002 * 0.1 / 0.2, rel=1e-6)


@pytest.mark.parametrize(("celsius", "conductivity"), [(-100.0, 100.0), (500.0, 300.0)])
def test_outside_the_table_its_end_value_is_held(
    tmp_path: Path, celsius: float, conductivity: float
) -> None:
    model, _ = read(tmp_path, "BULK B = [2000.0, 800.0, k_t];\n")
    build_at(model, celsius)
    gl = model.tmm.conductive_couplings.get_coupling_value(1, 2)
    assert gl == pytest.approx(conductivity * 0.002 * 0.1 / 0.2, rel=1e-6)


def test_a_specific_heat_table_sets_the_capacity(tmp_path: Path) -> None:
    model, _ = read(tmp_path, "BULK B = [2000.0, c_t, 50.0];\n")
    build_at(model, 50.0)
    assert model.tmm.nodes.get_C(1) == pytest.approx(2000.0 * 600.0 * 0.002 * 0.2 * 0.1)


def test_a_copy_keeps_the_table_until_a_number_replaces_it(tmp_path: Path) -> None:
    model, _ = read(
        tmp_path,
        "BULK A = [2000.0, 800.0, k_t];\nBULK B;\nB = A;\nREAL rho = B.DENSITY;\n"
        "BULK Z;\nZ = A;\nZ.COND = 5.0;\n",
    )
    materials = {
        item.thermal_mesh.side1_material.conductivity_table
        for item in model.gmm.children_recursive()
        if isinstance(item, pcc.gmm.GeometryItem) and item.name == "P"
    }
    assert materials == {"k_t"}
