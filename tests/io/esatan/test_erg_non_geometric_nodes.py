"""NON_GEOMETRIC_THERMAL_NODE: nodes with no surface, read into the model and its network."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector

_MATERIALS = (
    "BULK Ti;\nTi = [4500.0, 520.0, 7.0];\n"
    "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 0.5, ymax = 0.5, nbase = 1, bulk = Ti, "
    "thick = 0.002);\n"
)


def read(tmp_path: Path, body: str, root: str) -> tuple[pc.ThermalModel, DiagnosticCollector]:
    path = tmp_path / "model.erg"
    path.write_text(
        f"BEGIN_MODEL M\n{_MATERIALS}{body}\nGEOMETRY M;\nM = {root};\nEND_MODEL\n",
        encoding="utf-8",
    )
    model = pc.ThermalModel("M")
    return model, model.gmm.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)


def node(number: int, arguments: str) -> str:
    return (
        f"GEOMETRY N{number};\n"
        f"N{number} = NON_GEOMETRIC_THERMAL_NODE(node_number = {number}, {arguments});\n"
    )


def test_the_capacity_follows_bulk_and_volume_before_an_override(tmp_path: Path) -> None:
    """Bulk and volume give the capacity even beside an override; an override alone gives it."""
    model, diagnostics = read(
        tmp_path,
        node(701, 'bulk = Ti, volume = 2.0e-4, capacitance_override = 9.0, label1 = "both"')
        + node(702, "bulk = Ti, volume = 1.0e-4")
        + node(703, "capacitance_override = 4.5, origin = [0.1, 0.2, 0.3]"),
        "P + N701 + N702 + N703",
    )
    nodes = {item.node_number: item for item in model.gmm.non_geometric_nodes}
    assert nodes[701].capacity() == pytest.approx(2.0e-4 * 4500.0 * 520.0)
    assert nodes[701].label == "both"
    assert nodes[702].capacity() == pytest.approx(1.0e-4 * 4500.0 * 520.0)
    assert nodes[703].capacity() == pytest.approx(4.5)
    assert nodes[703].position == pytest.approx((0.1, 0.2, 0.3))
    assert "ERG_NON_GEOMETRIC_OVERRIDE" in diagnostics.codes()


@pytest.mark.parametrize(
    "arguments", ["volume = 1.0e-4", "bulk = Ti", 'label1 = "none"', "capacitance_override = Q"]
)
def test_a_node_without_the_inputs_of_a_capacity_is_refused(tmp_path: Path, arguments: str) -> None:
    model, diagnostics = read(tmp_path, node(704, arguments), "P + N704")
    assert model.gmm.non_geometric_nodes == []
    assert "ERG_NON_GEOMETRIC_NODE" in diagnostics.codes()


@pytest.mark.parametrize(
    "bulk",
    ["", "BULK X;\n", "BULK X;\nX.DENSITY = 2700.0;\n"],
    ids=["unknown", "without values", "with one value"],
)
def test_a_node_whose_bulk_is_not_defined_is_left_out(tmp_path: Path, bulk: str) -> None:
    """The rest of the file is read: it is an ERROR on the node, not an exception."""
    body = bulk + node(704, "bulk = X, volume = 1.0e-4") + node(705, "bulk = Ti, volume = 1.0e-4")
    model, diagnostics = read(tmp_path, body, "P + N704 + N705")
    assert [n.node_number for n in model.gmm.non_geometric_nodes] == [705]
    (said,) = [d for d in diagnostics if d.code == "ERG_NON_GEOMETRIC_NODE"]
    assert "'N704' was left out: its bulk is not defined" in said.message


@pytest.mark.parametrize("override", ["", ", capacitance_override = 4.5"])
def test_a_node_whose_volume_is_not_defined_is_left_out(tmp_path: Path, override: str) -> None:
    """It was read with a volume, and so a capacity, of 0 and nothing said."""
    model, diagnostics = read(tmp_path, node(704, "bulk = Ti, volume = Q" + override), "P + N704")
    assert model.gmm.non_geometric_nodes == []
    (said,) = [d for d in diagnostics if d.code == "ERG_NON_GEOMETRIC_NODE"]
    assert "'N704' was left out: its volume is not defined" in said.message


def test_a_node_with_a_negative_volume_is_left_out(tmp_path: Path) -> None:
    """It was read with a negative capacity and nothing said."""
    body = node(704, "bulk = Ti, volume = -1.0e-4") + node(705, "bulk = Ti, volume = 0.0")
    model, diagnostics = read(tmp_path, body, "P + N704 + N705")
    assert [(n.node_number, n.capacity()) for n in model.gmm.non_geometric_nodes] == [(705, 0.0)]
    (said,) = [d for d in diagnostics if d.code == "ERG_NON_GEOMETRIC_NODE"]
    assert "'N704' was left out: its volume is negative" in said.message


def test_a_negative_capacity_is_none(tmp_path: Path) -> None:
    body = node(704, "capacitance_override = -9.0") + node(705, "capacitance_override = 9.0")
    model, diagnostics = read(tmp_path, body, "P + N704 + N705")
    capacities = {n.node_number: n.capacity() for n in model.gmm.non_geometric_nodes}
    assert capacities == {704: 0.0, 705: 9.0}
    (said,) = [d for d in diagnostics if d.code == "ERG_NEGATIVE_CAPACITY"]
    assert "'N704'" in said.message


def _auto_plate(name: str, cells: int, x: float) -> str:
    return (
        f"GEOMETRY {name};\n{name} = SHELL_RECTANGLE(point1 = [{x}, 0.0, 0.0], "
        f"point2 = [{x + 0.2}, 0.0, 0.0], point4 = [{x}, 0.1, 0.0], nodes1 = {cells});\n"
    )


def test_a_node_without_a_number_is_numbered_where_it_stands(tmp_path: Path) -> None:
    """One sequence in the model's order, through the node: 1, 2 / 3 / 4."""
    model, diagnostics = read(
        tmp_path,
        _auto_plate("Q1", 2, 0.0)
        + "GEOMETRY N;\nN = NON_GEOMETRIC_THERMAL_NODE(capacitance_override = 1.0);\n"
        + _auto_plate("Q2", 1, 1.0),
        "Q1 + N + Q2",
    )
    (node,) = model.gmm.non_geometric_nodes
    assert node.node_number == 3
    assert model.gmm.get_item("Q1").thermal_mesh.node1_start == 1
    assert model.gmm.get_item("Q2").thermal_mesh.node1_start == 4
    assert "ERG_AUTO_NODE_NUMBERS" in diagnostics.codes()


def test_automatic_numbers_pass_over_a_node_number(tmp_path: Path) -> None:
    """A surface without nbase is not numbered onto a node's stated number."""
    model, _ = read(
        tmp_path, node(1, "capacitance_override = 3.0") + _auto_plate("A", 1, 1.0), "N1 + A"
    )
    model.build_tmm_from_gmm()
    assert model.gmm.get_item("A").thermal_mesh.node1_start == 2
    assert sorted(model.tmm.nodes.node_numbers()) == [1, 2]


def test_a_geometry_given_a_node_names_the_node(tmp_path: Path) -> None:
    """``G = N;`` makes G another name of the node: a sum taking G takes the node."""
    model, diagnostics = read(
        tmp_path,
        node(707, "capacitance_override = 1.5") + "GEOMETRY G;\nG = N707;\n",
        "P + G",
    )
    assert [item.node_number for item in model.gmm.non_geometric_nodes] == [707]
    assert not {"ERG_UNKNOWN_GEOMETRY_VALUE", "ERG_UNREACHED_GEOMETRY"} & diagnostics.codes()


def test_a_geometry_given_a_node_and_then_a_shape_is_the_shape(tmp_path: Path) -> None:
    model, _ = read(
        tmp_path,
        node(708, "capacitance_override = 1.5")
        + "GEOMETRY G;\nG = N708;\n"
        + "G = SHELL_SCS_RECTANGLE(xmax = 0.2, ymax = 0.2, nbase = 30);\n",
        "P + G",
    )
    assert model.gmm.non_geometric_nodes == []
    assert model.gmm.get_item("G").thermal_mesh.node1_start == 30


def test_only_the_nodes_the_model_reaches_are_kept(tmp_path: Path) -> None:
    """A sum of nodes alone still holds them, inside the model or not."""
    model, diagnostics = read(
        tmp_path,
        node(705, "capacitance_override = 1.0")
        + node(706, "capacitance_override = 2.0")
        + node(712, "capacitance_override = 2.5")
        + "GEOMETRY G;\nG = N706 + N712;\n",
        "P + G",
    )
    assert [item.node_number for item in model.gmm.non_geometric_nodes] == [706, 712]
    assert "ERG_UNREACHED_GEOMETRY" in diagnostics.codes()


def test_the_network_holds_the_nodes_with_capacity_and_no_area(tmp_path: Path) -> None:
    model, _ = read(
        tmp_path,
        node(707, "bulk = Ti, volume = 1.0e-4") + node(708, "capacitance_override = 3.0"),
        "P + N707 + N708",
    )
    report = model.build_tmm_from_gmm()
    nodes = model.tmm.nodes
    assert sorted(nodes.node_numbers()) == [1, 707, 708]
    assert report.nodes_created == 3
    assert report.non_geometric_nodes == 2
    assert nodes.get_C(707) == pytest.approx(1.0e-4 * 4500.0 * 520.0)
    assert nodes.get_C(708) == pytest.approx(3.0)
    assert nodes.get_a(708) == 0.0


def test_a_bulk_changed_after_the_node_is_followed(tmp_path: Path) -> None:
    model, _ = read(
        tmp_path, node(710, "bulk = Ti, volume = 1.0e-4") + "Ti.DENSITY = 4000.0;\n", "N710 + P"
    )
    (item,) = model.gmm.non_geometric_nodes
    assert item.capacity() == pytest.approx(1.0e-4 * 4000.0 * 520.0)


def test_a_number_a_surface_has_is_refused_by_the_build(tmp_path: Path) -> None:
    model, _ = read(tmp_path, node(1, "capacitance_override = 3.0"), "P + N1")
    with pytest.raises(ValueError, match="another node of the model has"):
        model.build_tmm_from_gmm()
