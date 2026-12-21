"""``DEFINE_CONDUCTIVE_INTERFACE(connect_type = "FUSED")``: a joint along a shared edge.

One conductor per pair of edge cells whose whole edges meet, the two cells'
halves in series; a pair sharing part of an edge is refused by name, and
nothing joins the shells where no interface names them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector

K = 120.0
_PLATES = (
    f"BULK AL;\nAL = [2700.0, 900.0, {K}];\n"
    "GEOMETRY A;\nA = SHELL_RECTANGLE(point1 = [0.0, 0.0, 0.0], point2 = [0.4, 0.0, 0.0], "
    "point4 = [0.0, 0.2, 0.0], nodes1 = 2, nodes2 = 2, nbase1 = 1, nbase2 = 1, bulk = AL, "
    "thick = 1.0e-3);\n"
    "GEOMETRY B;\nB = SHELL_RECTANGLE(point1 = [0.4, 0.0, 0.0], point2 = [0.4, 0.2, 0.0], "
    "point4 = [0.4, 0.0, 0.3], nodes1 = {along}, nodes2 = 1, nbase1 = 11, nbase2 = 11, "
    "bulk = AL, thick = 2.0e-3);\n"
)


def build(
    tmp_path: Path, joint: str, along: int = 2
) -> tuple[pc.ThermalModel, DiagnosticCollector]:
    path = tmp_path / "model.erg"
    path.write_text(
        f"BEGIN_MODEL M\n{_PLATES.format(along=along)}{joint}\nM = A + B;\nEND_MODEL\n",
        encoding="utf-8",
    )
    model = pc.ThermalModel("M")
    diagnostics = model.gmm.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)
    model.build_tmm_from_gmm()
    return model, diagnostics


def joint(start: str, end: str, connect: str = "FUSED") -> str:
    return (
        "CONDUCTIVE_INTERFACE CI;\nDEFINE_CONDUCTIVE_INTERFACE(conductive_interface = CI, "
        f"primitiveA = A, primitiveB = B, start_point = {start}, end_point = {end}, "
        f'connect_type = "{connect}");\n'
    )


def links(model: pc.ThermalModel) -> dict[tuple[int, int], float]:
    """The conductors between A's edge cells and B's (a missing one reads 0)."""
    couplings = model.tmm.conductive_couplings
    found = {
        (a, b): couplings.get_coupling_value(a, b)
        for a in (2, 4)
        for b in (11, 12, 13)
        if model.tmm.nodes.is_node(b)
    }
    return {pair: value for pair, value in found.items() if value > 0.0}


def test_a_full_edge_joins_each_pair_of_cells_in_series(tmp_path: Path) -> None:
    model, diagnostics = build(tmp_path, joint("[0.4, 0.0, 0.0]", "[0.4, 0.2, 0.0]"))
    # A's edge cells are 0.1 along the edge and 0.2 deep, B's 0.1 and 0.3 deep:
    # each half is k t w / (depth / 2).
    half_a = K * 1.0e-3 * 0.1 / 0.1
    half_b = K * 2.0e-3 * 0.1 / 0.15
    expected = 1.0 / (1.0 / half_a + 1.0 / half_b)
    found = links(model)
    assert set(found) == {(2, 11), (4, 12)}
    for value in found.values():
        assert value == pytest.approx(expected, rel=1e-4)
    assert "ERG_NOT_IMPLEMENTED" not in diagnostics.codes()


def test_a_stretch_joins_only_the_cells_inside_it(tmp_path: Path) -> None:
    model, _ = build(tmp_path, joint("[0.4, 0.0, 0.0]", "[0.4, 0.1, 0.0]"))
    assert set(links(model)) == {(2, 11)}


def test_cells_sharing_part_of_an_edge_join_by_their_far_fields(tmp_path: Path) -> None:
    """2 cells against 3: each pair that shares part of an edge is joined.

    Each half is ESATAN's far field of its cell to the part it shares (the core's
    cell_far_field), as ESATAN does across an interface whose meshes do not match.
    """
    model, diagnostics = build(tmp_path, joint("[0.4, 0.0, 0.0]", "[0.4, 0.2, 0.0]"), along=3)
    found = links(model)
    assert set(found) == {(2, 11), (2, 12), (4, 12), (4, 13)}
    assert "ERG_INTERFACE_PARTIAL_EDGE" not in diagnostics.codes()
    # The two outer pairs and the two middle ones are mirror images.
    assert found[(2, 11)] == pytest.approx(found[(4, 13)], rel=2e-3)
    assert found[(2, 12)] == pytest.approx(found[(4, 12)], rel=2e-3)


def test_shells_that_only_touch_are_not_joined(tmp_path: Path) -> None:
    model, _ = build(tmp_path, "")
    assert links(model) == {}


def test_another_connection_type_stays_a_record(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, joint("[0.4, 0.0, 0.0]", "[0.4, 0.2, 0.0]", connect="CONTACT")
    )
    assert links(model) == {}
    assert "ERG_NOT_IMPLEMENTED" in diagnostics.codes()


def test_an_interface_survives_a_write_with_its_shells_placed(tmp_path: Path) -> None:
    """The ends are in the first shell's own frame, which a written file puts in the model's."""
    model, _ = build(tmp_path, joint("[0.4, 0.0, 0.0]", "[0.4, 0.2, 0.0]"))
    # The same file, its model turned and moved as a whole.
    placed = pc.ThermalModel("M")
    placed.gmm.io.read_esatan_erg(tmp_path / "model.erg", on_diagnostic=lambda _note: None)
    (root,) = placed.gmm.children
    root.transform = pc.gmm.CoordinateTransformation.from_euler((1.0, 2.0, 3.0), (0.3, 0.2, 0.1))
    placed.build_tmm_from_gmm()
    assert links(placed) == pytest.approx(links(model), rel=1e-9)

    path = tmp_path / "written.erg"
    placed.gmm.io.write_esatan_erg(path, on_diagnostic=lambda _note: None)
    back = pc.ThermalModel("M")
    back.gmm.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)
    back.build_tmm_from_gmm()
    assert set(links(back)) == {(2, 11), (4, 12)}
    assert links(back) == pytest.approx(links(model), rel=1e-6)


def test_an_interface_of_a_shell_not_in_the_file_is_skipped_by_name(tmp_path: Path) -> None:
    model, _ = build(tmp_path, "")
    model.gmm.add_edge_interface(
        pc.gmm.EdgeInterface("GHOST", "A", "nowhere", (0.4, 0.0, 0.0), (0.4, 0.2, 0.0))
    )
    path = tmp_path / "written.erg"
    notes = model.gmm.io.write_esatan_erg(path, on_diagnostic=lambda _note: None)
    assert "ERG_WRITE_INTERFACE" in notes.codes()
    assert "CONDUCTIVE_INTERFACE" not in path.read_text(encoding="utf-8")
