"""Nodes a geometry model holds beside its shapes: the build and the writers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.gmm import GeometryItem, NonGeometricNode, ThermalMesh
from pycanha.gmm.materials import BulkMaterial
from pycanha.gmm.primitives import Rectangle

if TYPE_CHECKING:
    from pathlib import Path

TITANIUM = BulkMaterial("Ti", 4500.0, 7.0, 520.0)


def model_with(*nodes: NonGeometricNode) -> pc.ThermalModel:
    model = pc.ThermalModel("M")
    mesh = ThermalMesh()
    mesh.node1_start = mesh.node2_start = 1
    model.gmm.add(GeometryItem("P", Rectangle([0, 0, 0], [1, 0, 0], [0, 1, 0]), mesh))
    for node in nodes:
        model.gmm.add_non_geometric_node(node)
    return model


def test_the_capacity_is_the_bulks_when_there_is_one() -> None:
    held = NonGeometricNode("N", 5, capacitance=9.0, volume=2.0e-4, bulk=TITANIUM)
    assert held.capacity() == pytest.approx(2.0e-4 * 4500.0 * 520.0)
    assert NonGeometricNode("Q", 6, capacitance=9.0).capacity() == pytest.approx(9.0)


def test_the_build_adds_them_with_capacity_position_and_no_area() -> None:
    model = model_with(NonGeometricNode("N", 5, capacitance=3.0, position=(0.1, 0.2, 0.3)))
    report = model.build_tmm_from_gmm()
    nodes = model.tmm.nodes
    assert sorted(nodes.node_numbers()) == [1, 5]
    assert report.nodes_created == 2
    assert report.non_geometric_nodes == 1
    assert nodes.get_C(5) == pytest.approx(3.0)
    assert nodes.get_a(5) == 0.0
    node = nodes.get_node_from_node_num(5)
    assert (node.fx, node.fy, node.fz) == pytest.approx((0.1, 0.2, 0.3))


def test_the_free_function_adds_them_too() -> None:
    model = model_with(NonGeometricNode("N", 5, capacitance=3.0))
    pc.conduction.build_tmm_from_gmm(model, pc.conduction.TmmBuildOptions())
    assert model.tmm.nodes.is_node(5)


def test_a_number_the_network_already_has_is_refused() -> None:
    model = model_with(NonGeometricNode("N", 1, capacitance=3.0))
    with pytest.raises(ValueError, match="another node of the model has"):
        model.build_tmm_from_gmm()


def test_the_erg_writer_writes_them_and_they_read_back(tmp_path: Path) -> None:
    model = model_with(
        NonGeometricNode("N", 5, volume=1.0e-4, bulk=TITANIUM, position=(1, 2, 3), label="lump")
    )
    path = tmp_path / "out.erg"
    diagnostics = model.gmm.io.write_esatan_erg(path, name="M")
    text = path.read_text(encoding="utf-8")
    assert "NON_GEOMETRIC_THERMAL_NODE" in text
    assert "ERG_WRITE_EMPTY_MODEL" not in diagnostics.codes()
    assert '"lump"' in text


def test_the_steptas_writer_names_what_it_cannot_write(tmp_path: Path) -> None:
    model = model_with(NonGeometricNode("N", 5, capacitance=3.0))
    diagnostics = model.gmm.io.write_steptas(tmp_path / "out.stp", name="M")
    assert "TAS_WRITE_NON_GEOMETRIC_NODE" in diagnostics.codes()
