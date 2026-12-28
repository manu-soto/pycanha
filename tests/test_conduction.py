"""The conduction subpackage: reaching the gmm -> tmm builder from pycanha.

The builder itself is the core's, and is tested there.  What is tested here is
the layer pycanha puts on top of it: that the whole engine is reachable without
importing ``pycanha_core``, that a build report reads in the same vocabulary as
the file readers' diagnostics, and that the two active-side selectors decide
between them which sides become nodes and which of those also conduct.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pycanha_core as pcc
import pytest

import pycanha as pc
from pycanha.gmm import ActiveSide, GeometryItem, ThermalMesh
from pycanha.gmm.materials import BulkMaterial
from pycanha.gmm.primitives import Rectangle
from pycanha.io.diagnostics import Severity

if TYPE_CHECKING:
    from pycanha_core.conduction import TmmBuildReport

ALU = BulkMaterial("Alu", 2700.0, 160.0, 900.0)


def plate(*, bulk: bool = True) -> ThermalMesh:
    """A 2x2-cell square, numbered on both sides, ready to conduct."""
    mesh = ThermalMesh([0.0, 0.5, 1.0], [0.0, 0.5, 1.0])
    mesh.node1_start, mesh.node1_step = 100, 1
    mesh.node2_start, mesh.node2_step = 200, 1
    mesh.side1_thick = mesh.side2_thick = 0.002
    if bulk:
        mesh.side1_material = mesh.side2_material = ALU
    return mesh


def built(mesh: ThermalMesh) -> tuple[pc.ThermalModel, TmmBuildReport]:
    model = pc.ThermalModel()
    model.gmm.add(GeometryItem("P", Rectangle([0, 0, 0], [1, 0, 0], [0, 1, 0]), mesh))
    return model, model.build_tmm_from_gmm()


# -- reaching the builder ---------------------------------------------------


def test_a_model_builds_its_own_conductive_network() -> None:
    """``build_tmm_from_gmm`` reaches a pycanha ThermalModel, not only a core one."""
    model, report = built(plate())
    assert report.items_processed == 1
    # Four cells a side, numbered one apart, plus a conductor per adjacency and
    # one through the thickness of each face pair.
    assert report.nodes_created == 8
    assert report.conductors_created == 12
    assert model.tmm.nodes.num_nodes == 8


def test_the_builder_is_also_a_free_function() -> None:
    model = pc.ThermalModel()
    model.gmm.add(GeometryItem("P", Rectangle([0, 0, 0], [1, 0, 0], [0, 1, 0]), plate()))
    report = pc.conduction.build_tmm_from_gmm(model, pc.conduction.TmmBuildOptions())
    assert report.nodes_created == 8


def test_a_second_build_keeps_what_the_user_set() -> None:
    """A rebuild writes the generated values again and leaves the user's."""
    model, first = built(plate())
    nodes = model.tmm.nodes
    number = nodes.get_node_num_from_idx(0)
    other = nodes.get_node_num_from_idx(1)
    assert number is not None
    assert other is not None
    generated = nodes.get_C(other)
    nodes.set_C(number, 123.0)
    item = model.gmm.get_item("P")
    item.thermal_mesh.side1_thick = item.thermal_mesh.side2_thick = 0.004

    report = model.build_tmm_from_gmm()

    assert report.nodes_created == first.nodes_created
    assert report.existing.merged
    assert report.existing.in_place
    assert nodes.num_nodes == first.nodes_created
    assert nodes.get_C(number) == 123.0
    assert nodes.get_C(other) == pytest.approx(2.0 * generated)


# -- either physics makes a node; only conduction makes a conductor ---------


def test_a_side_active_in_either_physics_becomes_nodes() -> None:
    """Conduction on one side only still leaves the other side's nodes standing.

    A radiating surface has a temperature whether or not it conducts, so it
    needs a node.  What the conductive selector decides is the conductors: the
    four in-plane links of side 1, and none through the thickness, which would
    need both sides conducting.
    """
    mesh = plate()
    mesh.conductive_active_side = ActiveSide.SIDE1
    _, report = built(mesh)
    assert report.nodes_created == 8
    assert report.conductors_created == 4
    assert "InactiveSideSkipped" in {note.code for note in pc.conduction.diagnostics(report)}


def test_radiating_without_conducting_builds_nodes_but_no_conductors() -> None:
    """The ESATAN "Radiative" surface: capacitance and a temperature, no links.

    Dropping it entirely would lose a surface the radiative model still
    exchanges with; giving it conductors would build a network it never asked
    for.
    """
    mesh = plate()
    mesh.radiative_active_side = ActiveSide.BOTH
    mesh.conductive_active_side = ActiveSide.NONE
    model, report = built(mesh)
    assert report.nodes_created == 8
    assert report.conductors_created == 0
    # Nodes with real capacitance, not placeholders.
    assert all(model.tmm.nodes.get_C(number) > 0.0 for number in (100, 200))


def test_a_side_active_in_neither_physics_is_dropped() -> None:
    mesh = plate()
    mesh.radiative_active_side = ActiveSide.NONE
    mesh.conductive_active_side = ActiveSide.NONE
    _, report = built(mesh)
    assert report.nodes_created == 0
    assert report.conductors_created == 0


# -- diagnostics read like the readers' ------------------------------------


def test_a_report_becomes_diagnostics_in_the_shared_vocabulary() -> None:
    _, report = built(plate(bulk=False))
    notes = pc.conduction.diagnostics(report)
    assert [note.code for note in notes] == ["MissingBulk", "MissingBulk"]
    assert all(note.severity is Severity.WARNING for note in notes)
    # The geometry the builder was working on becomes the diagnostic's source.
    assert all(note.source == "P" for note in notes)


def test_every_diagnostic_code_has_a_severity() -> None:
    """A code the core adds must be classified rather than silently defaulted."""
    unclassified = [
        code.name
        for code in pcc.conduction.DiagnosticCode
        if pcc.conduction.diagnostic_code_name(code) not in pc.conduction._SEVERITIES
    ]
    assert not unclassified, f"conduction codes with no severity: {unclassified}"


def test_a_summary_counts_repeats_rather_than_repeating_them() -> None:
    _, report = built(plate(bulk=False))
    text = pc.conduction.summary(report)
    # What was built, then the diagnostics grouped by code with a count rather
    # than one line each.
    assert "8 nodes, 0 conductors from 1 items (0 skipped)" in text
    assert "warning: [MissingBulk] x2" in text
    assert text.count("[MissingBulk]") == 1


def test_a_clean_build_says_so() -> None:
    _, report = built(plate())
    assert "no diagnostics" in pc.conduction.summary(report)


# -- what 0.22 changed in the build -------------------------------------------


def test_the_build_leaves_the_node_area_to_assign_node_areas() -> None:
    model, _ = built(plate())
    nodes = model.tmm.nodes
    # Capacities come from the exact face areas; the area attribute is not set.
    assert nodes.get_C(100) == pytest.approx(2700.0 * 900.0 * 0.002 * 0.25)
    assert nodes.get_a(100) == 0.0
    report = pc.conduction.assign_node_areas(model)
    assert report.rejected == 0
    assert nodes.get_a(100) == pytest.approx(0.25)


def test_a_cut_item_is_built_and_says_what_the_cut_removed() -> None:
    model = pc.ThermalModel()
    panel = GeometryItem("P", Rectangle([0, 0, 0], [1, 0, 0], [0, 1, 0]), plate())
    # A cylinder of radius 0.3 on the z axis takes a quarter disc out of the
    # face pair at the origin corner.
    hole = GeometryItem(
        "hole",
        pc.gmm.Cylinder((0, 0, -1), (0, 0, 1), (0.3, 0, -1), 0.3, 0.0, 6.283185307179586),
        ThermalMesh(),
    )
    model.gmm.add(panel - hole)
    report = model.build_tmm_from_gmm()
    assert report.nodes_created == 8
    assert report.face_pairs_cut == 1
    assert report.face_pairs_removed == 0
    # Its links stay, from the far field of what the cut keeps of it.
    assert report.links_trimmed > 0
    assert report.links_removed == 0

    codes = {item.code: item.severity for item in pc.conduction.diagnostics(report)}
    assert codes["CutFacePairs"] is Severity.WARNING
    text = pc.conduction.summary(report)
    assert f"cuts: 1 face pairs cut, 0 removed, {report.links_trimmed} in-plane" in text

    # The cut face pair keeps the area that survives, so less capacity.
    full = 2700.0 * 900.0 * 0.002 * 0.25
    assert model.tmm.nodes.get_C(101) == pytest.approx(full)
    assert model.tmm.nodes.get_C(100) < full


def test_a_clean_build_has_no_cut_line() -> None:
    _, report = built(plate())
    assert "cuts:" not in pc.conduction.summary(report)
