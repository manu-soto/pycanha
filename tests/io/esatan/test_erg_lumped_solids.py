"""Lumped-parameter solids: volume nodes, surface nodes, and the conductors between them.

A box gives one volume node per cell (the cell's capacity, no area), then one
surface node per boundary cell face (its area, no capacity), joined by the
bulk's conductivity times area over length.  A cylinder gives the same node set;
along its axis it conducts over area and length, across it by the far-field
conductance of each cell's cross-section as ESATAN meshes it (12 x 12), and
around its axis and to a sector's flat faces by the far field to a straight edge.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest

import pycanha as pc

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector


def arc_conductance(span: float, inner: float, outer: float, *, to_outer: bool) -> float:
    """A cell section's far-field conductance to an arc, on ESATAN's 12 x 12 mesh."""
    return float(pc.conduction.sector_arc_conductance(span, inner / outer, to_outer, 12))


RHO, CP, K = 2000.0, 800.0, 150.0
_COMMON = (
    'analysis_type = "Lumped Parameter", bulk = B, meshType1 = "regular", ratio1 = 1.0, '
    'meshType2 = "regular", ratio2 = 1.0, meshType3 = "regular", ratio3 = 1.0, ndeltaVolume = 1'
)


def build(tmp_path: Path, body: str) -> tuple[pc.ThermalModel, DiagnosticCollector]:
    path = tmp_path / "model.erg"
    path.write_text(
        f"BEGIN_MODEL M\nBULK B;\nB = [{RHO}, {CP}, {K}];\n{body}\nM = S;\nEND_MODEL\n",
        encoding="utf-8",
    )
    model = pc.ThermalModel("M")
    diagnostics = model.gmm.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)
    model.build_tmm_from_gmm()
    pc.conduction.assign_node_areas(model)
    return model, diagnostics


def box(counts: str = "nodes1 = 2, nodes2 = 2, nodes3 = 1") -> str:
    return (
        "GEOMETRY S;\nS = SOLID_RECTANGLE_POINTS(point1 = [1.0, 0.0, 0.0], "
        "point2 = [1.4, 0.0, 0.0], point4 = [1.0, 0.2, 0.0], point5 = [1.0, 0.0, 0.1], "
        f"{counts}, nbaseVolume = 500, {_COMMON});"
    )


def test_a_box_gives_volume_nodes_then_one_surface_node_per_boundary_face(
    tmp_path: Path,
) -> None:
    model, diagnostics = build(tmp_path, box())
    nodes = model.tmm.nodes
    # Cells 0.2 x 0.1 x 0.1: four volume nodes, then 4 + 4 + 2 + 2 + 2 + 2 faces.
    assert [n for n in range(500, 520) if nodes.is_node(n)] == list(range(500, 520))
    assert not nodes.is_node(520)
    for volume in range(500, 504):
        assert nodes.get_C(volume) == pytest.approx(0.2 * 0.1 * 0.1 * RHO * CP)
        assert nodes.get_a(volume) == 0.0
    # The bottom faces first (0.2 x 0.1), the faces normal to direction 1 last (0.1 x 0.1).
    assert nodes.get_a(504) == pytest.approx(0.02)
    assert nodes.get_C(504) == 0.0
    assert nodes.get_a(519) == pytest.approx(0.01)
    assert "ERG_UNSUPPORTED_CONSTRUCT" not in diagnostics.codes()


def test_a_box_conducts_over_area_and_length(tmp_path: Path) -> None:
    model, _ = build(tmp_path, box())
    gl = model.tmm.conductive_couplings.get_coupling_value
    # Neighbours along direction 1: 0.1 x 0.1 over 0.2; along direction 2: 0.2 x 0.1 over 0.1.
    assert gl(500, 501) == pytest.approx(K * 0.01 / 0.2)
    assert gl(500, 502) == pytest.approx(K * 0.02 / 0.1)
    # To its bottom face: 0.2 x 0.1 over half of 0.1; to its direction-1 face: 0.1 x 0.1 over 0.1.
    assert gl(500, 504) == pytest.approx(K * 0.02 / 0.05)
    assert gl(500, 516) == pytest.approx(K * 0.01 / 0.1)


def test_a_cylinder_gives_its_nodes_and_its_end_conductors(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY S;\nS = SOLID_CYLINDER_POINTS(point1 = [0.0, 0.0, 0.0], "
        "point2 = [0.0, 0.0, 0.3], point3 = [0.1, 0.0, 0.0], nodes1 = 4, nodes2 = 1, "
        f"nodes3 = 1, nbaseVolume = 700, {_COMMON});",
    )
    nodes = model.tmm.nodes
    # Four sectors, then four curved faces, four base faces and four top faces.
    assert [n for n in range(700, 720) if nodes.is_node(n)] == list(range(700, 716))
    sector = math.pi * 0.1**2 / 4
    assert nodes.get_C(700) == pytest.approx(sector * 0.3 * RHO * CP)
    assert nodes.get_a(704) == pytest.approx(2 * math.pi * 0.1 * 0.3 / 4, rel=1e-9)
    assert nodes.get_a(708) == pytest.approx(sector, rel=1e-9)
    # A sector's end face conducts over its 12-gon area, over half the length.
    span = math.pi / 2
    faceted = 0.5 * 0.1**2 * span * math.sin(span / 12) / (span / 12)
    gl = model.tmm.conductive_couplings.get_coupling_value
    assert gl(700, 708) == pytest.approx(K * faceted / 0.15)
    # To its curved face: the sector's far-field conductance over its length.
    curved = arc_conductance(span, 0.0, 0.1, to_outer=True)
    assert gl(700, 704) == pytest.approx(K * 0.3 * curved)
    # Around the axis, the two neighbours' far fields to their edge in series,
    # all the way round.
    assert gl(700, 701) > 0.0
    assert gl(703, 700) == pytest.approx(gl(700, 701))
    assert "ERG_SOLID_CONDUCTORS" not in diagnostics.codes()


def test_a_one_cell_cylinder_is_built_whole(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY S;\nS = SOLID_CYLINDER_POINTS(point1 = [0.0, 0.0, 0.0], "
        "point2 = [0.0, 0.0, 0.2], point3 = [0.05, 0.0, 0.0], nodes1 = 1, nodes2 = 1, "
        f"nodes3 = 1, nbaseVolume = 900, {_COMMON});",
    )
    gl = model.tmm.conductive_couplings.get_coupling_value
    # The disc heated at its centre, held on its rim: a little above 4 pi per unit length.
    assert gl(900, 901) == pytest.approx(
        K * 0.2 * arc_conductance(2 * math.pi, 0.0, 1.0, to_outer=True)
    )
    assert 4 * math.pi * K * 0.2 < gl(900, 901) < 1.02 * 4 * math.pi * K * 0.2
    assert "ERG_SOLID_CONDUCTORS" not in diagnostics.codes()


def test_a_cylinder_runs_along_its_axis_then_inwards_from_the_outer_ring(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY S;\nS = SOLID_CYLINDER_POINTS(point1 = [0.0, 0.0, 0.0], "
        "point2 = [0.0, 0.0, 0.3], point3 = [0.1, 0.0, 0.0], nodes1 = 1, nodes2 = 2, "
        f"nodes3 = 2, nbaseVolume = 700, {_COMMON});",
    )
    nodes = model.tmm.nodes
    # Volumes: outer ring low and high, inner core low and high; then the two
    # curved faces of the outer ring, the base (outer, inner) and the top.
    assert [n for n in range(700, 720) if nodes.is_node(n)] == list(range(700, 710))
    outer_ring, core = math.pi * (0.1**2 - 0.05**2), math.pi * 0.05**2
    assert nodes.get_C(700) == pytest.approx(outer_ring * 0.15 * RHO * CP)
    assert nodes.get_C(703) == pytest.approx(core * 0.15 * RHO * CP)
    assert nodes.get_a(704) == pytest.approx(2 * math.pi * 0.1 * 0.15, rel=1e-9)
    assert nodes.get_a(706) == pytest.approx(outer_ring, rel=1e-9)
    assert nodes.get_a(707) == pytest.approx(core, rel=1e-9)
    # Along the axis each ring conducts over its 12-gon area: over the cell's
    # length to its neighbour, over half of it to an end face.
    factor = math.sin(2 * math.pi / 12) / (2 * math.pi / 12)
    gl = model.tmm.conductive_couplings.get_coupling_value
    assert gl(700, 701) == pytest.approx(K * outer_ring * factor / 0.15)
    assert gl(700, 706) == pytest.approx(K * outer_ring * factor / 0.075)
    assert gl(703, 709) == pytest.approx(K * core * factor / 0.075)
    # Between rings: the outer ring's half to its inner arc and the core's half
    # to its rim, in series; to the curved face: the outer ring to its outer arc.
    full = 2 * math.pi
    ring = 1.0 / (
        1.0 / arc_conductance(full, 0.05, 0.1, to_outer=False)
        + 1.0 / arc_conductance(full, 0.0, 0.05, to_outer=True)
    )
    assert gl(700, 702) == pytest.approx(K * 0.15 * ring)
    assert gl(701, 703) == pytest.approx(K * 0.15 * ring)
    assert gl(700, 704) == pytest.approx(K * 0.15 * arc_conductance(full, 0.05, 0.1, to_outer=True))
    # The core has no curved face; with one cell around, nothing is missing.
    assert gl(702, 704) == 0.0
    assert "ERG_SOLID_CONDUCTORS" not in diagnostics.codes()


def sector(end: str, counts: str) -> str:
    return (
        "GEOMETRY S;\nS = SOLID_CYLINDER_POINTS(point1 = [0.0, 0.0, 0.0], "
        f"point2 = [0.0, 0.0, 0.2], point3 = [0.1, 0.0, 0.0], point4 = {end}, {counts}, "
        f"nbaseVolume = 300, {_COMMON});"
    )


def test_a_sector_adds_its_two_flat_faces_after_the_top(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, sector("[0.0, 0.1, 0.0]", "nodes1 = 2, nodes2 = 1, nodes3 = 2")
    )
    nodes = model.tmm.nodes
    # 4 volumes; 2 curved faces; base and top 4 each; flat faces: at angle
    # zero (outer ring, inner ring), then at 90 degrees.
    assert [n for n in range(300, 330) if nodes.is_node(n)] == list(range(300, 318))
    quarter_ring = math.pi * (0.1**2 - 0.05**2) / 4
    assert nodes.get_C(300) == pytest.approx(quarter_ring / 2 * 0.2 * RHO * CP)
    assert nodes.get_a(304) == pytest.approx(0.1 * (math.pi / 4) * 0.2, rel=1e-9)
    for flat in range(314, 318):
        assert nodes.get_a(flat) == pytest.approx(0.05 * 0.2)
        assert nodes.get_C(flat) == 0.0
    gl = model.tmm.conductive_couplings.get_coupling_value
    span = math.pi / 4
    assert gl(300, 304) == pytest.approx(K * 0.2 * arc_conductance(span, 0.05, 0.1, to_outer=True))
    ring = 1.0 / (
        1.0 / arc_conductance(span, 0.05, 0.1, to_outer=False)
        + 1.0 / arc_conductance(span, 0.0, 0.05, to_outer=True)
    )
    assert gl(300, 302) == pytest.approx(K * 0.2 * ring)
    # Around the axis, the two halves to the shared edge in series; to its flat
    # face, a cell's whole half: twice as much.  No wrap: it is a sector.
    around = gl(300, 301)
    assert around > 0.0
    assert gl(300, 314) == pytest.approx(2.0 * around)
    assert gl(301, 316) == pytest.approx(2.0 * around)
    assert "ERG_SOLID_CONDUCTORS" not in diagnostics.codes()


def test_a_sector_turns_counter_clockwise_about_its_axis(tmp_path: Path) -> None:
    # point4 on -y: three quarters of a turn, so the cell's middle lies at 135 degrees.
    model, _ = build(tmp_path, sector("[0.0, -0.1, 0.0]", "nodes1 = 1, nodes2 = 1, nodes3 = 1"))
    nodes = model.tmm.nodes
    assert nodes.get_C(300) == pytest.approx(0.75 * math.pi * 0.1**2 * 0.2 * RHO * CP)
    assert nodes.get_a(301) == pytest.approx(0.75 * 2 * math.pi * 0.1 * 0.2, rel=1e-9)
    gl = model.tmm.conductive_couplings.get_coupling_value
    curved = arc_conductance(1.5 * math.pi, 0.0, 0.1, to_outer=True)
    assert gl(300, 301) == pytest.approx(K * 0.2 * curved)


def test_a_mesh_that_is_not_uniform_is_refused(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, box("nodes1 = 2, nodes2 = 2, nodes3 = 1").replace("ratio1 = 1.0", "ratio1 = 2.0")
    )
    assert not model.tmm.nodes.is_node(500)
    assert "ERG_UNSUPPORTED_CONSTRUCT" in diagnostics.codes()
