"""Statements the .erg reader keeps as records instead of applying them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pycanha_core as pcc
import pytest

from pycanha.gmm import GeometryModel
from pycanha.io.diagnostics import Severity
from pycanha.io.esatan.geometry.deferred import Deferred
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector

if TYPE_CHECKING:
    from pathlib import Path

_PLATES = (
    "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 100, nbase2 = 200);\n"
    "GEOMETRY Q;\nQ = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 300);\n"
    "Q = TRANSLATE(object_name = Q, x_dist = 1.0);\n"
)


def read(tmp_path: Path, body: str) -> tuple[GeometryModel, DiagnosticCollector, Deferred]:
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{body}\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    report = model.io.read_esatan_erg(path)
    assert isinstance(report, DiagnosticCollector)
    assert report._deferred is not None
    return model, report, report._deferred


def _not_implemented(report: DiagnosticCollector) -> list[str]:
    return [d.message for d in report if d.code == "ERG_NOT_IMPLEMENTED"]


def test_a_model_with_nothing_deferred_reports_nothing(tmp_path: Path) -> None:
    _, report, deferred = read(tmp_path, _PLATES)
    assert deferred == Deferred()
    assert not _not_implemented(report)


def test_a_conductive_interface_is_kept(tmp_path: Path) -> None:
    """A connection type other than FUSED is not applied, and stays a record.

    A FUSED one between two shells is joined (test_erg_edge_interfaces.py).
    """
    _, report, deferred = read(
        tmp_path,
        _PLATES + "CONDUCTIVE_INTERFACE CI1;\n"
        "DEFINE_CONDUCTIVE_INTERFACE(conductive_interface = CI1, primitiveA = P, "
        "primitiveB = Q, start_point = [1.0, 0.0, 0.0], end_point = [1.0, 1.0, 0.0], "
        'connect_type = "CONTACT");',
    )
    (interface,) = deferred.conductive_interfaces
    assert (interface.name, interface.primitive_a, interface.primitive_b) == ("CI1", "P", "Q")
    assert interface.arguments["start_point"] == (1.0, 0.0, 0.0)
    assert interface.arguments["connect_type"] == "CONTACT"
    assert interface.line == 8
    assert interface.source.endswith("model.erg")
    assert "ERG_UNHANDLED_STATEMENT" not in report.codes()
    (message,) = _not_implemented(report)
    assert message.startswith("1 conductive interface read but not applied")
    assert "CI1" in message


def test_contact_zones_and_conductors_keep_their_values_and_names(tmp_path: Path) -> None:
    _, report, deferred = read(
        tmp_path,
        _PLATES + "REAL h = 150.0;\n"
        'CONTACT_ZONE Z;\nZ = DEFINE_CONTACT_ZONE(source_reference = "P:surface2", '
        'destination_reference = "Q:surface1", contact_conductance = h, maximum_gap = 0.01);\n'
        'CONDUCTOR K;\nK = CONDUCTIVE_CONDUCTOR(source_reference = "P:face1", '
        'destination_reference = "Q:face1", shape_factor = 2.0e-3, conductivity = Cu_k);',
    )
    (zone,) = deferred.contact_zones
    assert (zone.source_reference, zone.destination_reference) == ("P:surface2", "Q:surface1")
    assert zone.arguments["contact_conductance"] == pytest.approx(150.0)
    (conductor,) = deferred.user_conductors
    assert conductor.function == "CONDUCTIVE_CONDUCTOR"
    assert conductor.arguments["shape_factor"] == pytest.approx(2.0e-3)
    # A name that is not a value (here a property table) is kept as written.
    assert conductor.arguments["conductivity"] == "Cu_k"
    # These used to be read as plain values and fail to evaluate.
    assert "ERG_UNRESOLVED_VALUE" not in report.codes()
    assert len(_not_implemented(report)) == 2


def test_boundary_conditions_keep_their_kind(tmp_path: Path) -> None:
    _, _, deferred = read(
        tmp_path,
        _PLATES + 'BOUNDARY_CONDITION L;\nL = TOTAL_AREA_HEAT_LOAD(reference = "P", value = 5.0);\n'
        'BOUNDARY_CONDITION T;\nT = TEMPERATURE(reference = "Q", value = 32.0);\n'
        'BOUNDARY_CONDITION I;\nI = INITIAL_TEMPERATURE(reference = "M", value = 283.0);',
    )
    assert [
        (b.name, b.function, b.reference, b.arguments["value"])
        for b in deferred.boundary_conditions
    ] == [
        ("L", "TOTAL_AREA_HEAT_LOAD", "P", 5.0),
        ("T", "TEMPERATURE", "Q", 32.0),
        ("I", "INITIAL_TEMPERATURE", "M", 283.0),
    ]


def test_a_group_keeps_its_references(tmp_path: Path) -> None:
    _, report, deferred = read(tmp_path, _PLATES + 'GROUP G = {"P:face2", "Q"};')
    (group,) = deferred.groups
    assert (group.name, group.members) == ("G", ("P:face2", "Q"))
    assert "ERG_UNHANDLED_STATEMENT" not in report.codes()


def test_a_property_table_keeps_its_data(tmp_path: Path) -> None:
    """A table over time is not read, so it stays a record with its data.

    A table over the temperature is read and held for the bulks that take it
    (test_erg_property_tables.py), so it is no record.
    """
    _, report, deferred = read(
        tmp_path,
        "REAL K_data[4] = {100.0, 390.0, 300.0, 400.0};\n"
        'PROPERTY A;\nA = DEFINE_PROPERTY(data = K_data, dependence = "TIME");\n'
        'PROPERTY B = DEFINE_PROPERTY(data = K_data, dependence = "TIME");\n'
        'PROPERTY C = DEFINE_PROPERTY(data = K_data, dependence = "TEMPERATURE");',
    )
    assert [p.name for p in deferred.property_tables] == ["A", "B"]
    assert deferred.property_tables[0].arguments["data"] == (100.0, 390.0, 300.0, 400.0)
    assert deferred.property_tables[0].arguments["dependence"] == "TIME"
    assert "ERG_UNHANDLED_STATEMENT" not in report.codes()


def test_attributes_on_a_face_selection_are_kept(tmp_path: Path) -> None:
    _, report, deferred = read(
        tmp_path,
        _PLATES + 'DEFINE_GEOMETRY_ATTRIBUTES(geometry = P, faces = {1}, criticality = "HIGH");',
    )
    (attributes,) = deferred.face_attributes
    assert (attributes.name, attributes.selection) == ("P", "faces")
    assert attributes.arguments["criticality"] == "HIGH"
    assert "ERG_ATTRIBUTE_SELECTION" in report.codes()


def test_side_labels_and_through_thickness_are_kept_as_warnings(tmp_path: Path) -> None:
    _, report, deferred = read(
        tmp_path,
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 100, "
        'label1 = "top", criticality2 = "HIGH", through_cond = "EFFECTIVE", conductance = 5.0);\n'
        "GEOMETRY Q;\nQ = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 300, "
        'through_cond = "BULK");\n'
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 500, "
        'through_cond = "USER", conductance = 2.0);',
    )
    assert [(s.name, s.side, dict(s.arguments)) for s in deferred.side_labels] == [
        ("P", 1, {"label": "top"}),
        ("P", 2, {"criticality": "HIGH"}),
    ]
    # The kinds the build applies are no record; another kind is.
    (through,) = deferred.through_thickness
    assert through.name == "R"
    assert dict(through.arguments) == {"through_cond": "USER", "conductance": 2.0}
    severities = {d.severity for d in report if d.code == "ERG_NOT_IMPLEMENTED"}
    assert severities == {Severity.WARNING}


def test_a_cut_that_keeps_the_inside_is_kept(tmp_path: Path) -> None:
    _, report, deferred = read(
        tmp_path,
        _PLATES + "GEOMETRY C;\nC = SHELL_SCS_CYLINDER(radius = 0.2, hmin = -1.0, hmax = 1.0);\n"
        "GEOMETRY X;\nX = P - C;",
    )
    if hasattr(pcc.gmm, "CutSense"):
        # A core whose cut groups hold a sense makes the cut: nothing is kept aside.
        assert not deferred.keep_inside_cuts
        assert "ERG_CUTTER_SENSE" not in report.codes()
        return
    (cut,) = deferred.keep_inside_cuts
    assert (cut.name, cut.cutter, cut.arguments["sense"]) == ("X", "C", 1)
    assert "ERG_CUTTER_SENSE" in report.codes()


def test_non_geometric_nodes_and_solids_are_kept(tmp_path: Path) -> None:
    _, report, deferred = read(
        tmp_path,
        "GEOMETRY N;\nN = NON_GEOMETRIC_THERMAL_NODE(node_number = 815000, "
        "origin = [0.0, 0.0, -0.5], capacitance_override = 12.5);\n"
        "GEOMETRY S;\nS = SOLID_CYLINDER_PARAMS(radius = 0.05, hmin = 0.0, hmax = 0.01, "
        "nodes1 = 12, nbasevolume = 4000);",
    )
    (node,) = deferred.non_geometric_nodes
    assert (node.name, node.node_number) == ("N", 815000)
    assert node.arguments["capacitance_override"] == pytest.approx(12.5)
    (solid,) = deferred.solid_primitives
    assert (solid.name, solid.function, solid.arguments["nbasevolume"]) == (
        "S",
        "SOLID_CYLINDER_PARAMS",
        4000,
    )
    assert "ERG_UNSUPPORTED_CONSTRUCT" in report.codes()
    severities = {d.severity for d in report if d.code == "ERG_NOT_IMPLEMENTED"}
    assert severities == {Severity.UNSUPPORTED}
