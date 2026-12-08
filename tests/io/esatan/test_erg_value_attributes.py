"""Attributes of values and of built shells, edited or read with ``name.ATTRIBUTE``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from pycanha.gmm import GeometryModel

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector


def build(tmp_path: Path, body: str) -> tuple[GeometryModel, DiagnosticCollector]:
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{body}\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    return model, model.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)


def test_a_point_is_edited_and_read_by_its_parts(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "POINT corner = [0.0, 0.0, 0.0];\ncorner.Y = 2.0;\nGEOMETRY R;\n"
        "R = SHELL_RECTANGLE(point1 = corner, point2 = [1.0, corner.Y, 0.0], "
        "point4 = [0.0, 3.0, 0.0], nbase = 1);\n",
    )
    primitive = model.get_item("R").primitive
    assert primitive.surface_area() == pytest.approx(1.0)
    assert list(primitive.to_cartesian(np.array([0.0, 0.0]))) == pytest.approx([0.0, 2.0, 0.0])
    assert not diagnostics.codes()


def test_a_point_edited_after_a_shell_used_it_is_followed(tmp_path: Path) -> None:
    """A shell given the point by name follows an edit of one of its parts."""
    model, diagnostics = build(
        tmp_path,
        "POINT far = [0.2, 0.0, 0.0];\nGEOMETRY R;\n"
        "R = SHELL_RECTANGLE(point1 = [0.0, 0.0, 0.0], point2 = far, "
        "point4 = [0.0, 0.4, 0.0], nbase = 1);\nfar.X = 0.5;\n",
    )
    assert model.get_item("R").primitive.surface_area() == pytest.approx(0.2)
    assert diagnostics.codes() == {"ERG_FOLLOWED_VARIABLE"}


def test_a_point_read_in_an_expression_is_reported_when_edited(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "POINT far = [0.2, 0.0, 0.0];\nGEOMETRY R;\n"
        "R = SHELL_RECTANGLE(point1 = [0.0, 0.0, 0.0], point2 = [far.X, 0.0, 0.0], "
        "point4 = [0.0, 0.4, 0.0], nbase = 1);\nfar.X = 0.5;\n",
    )
    assert model.get_item("R").primitive.surface_area() == pytest.approx(0.08)
    assert diagnostics.codes() == {"ERG_REBOUND_VARIABLE"}


def test_a_coordinate_keeps_its_angles_before_its_origin(tmp_path: Path) -> None:
    """A COORDINATE is three angles then X, Y, Z: ``d.Y`` is its fifth value."""
    model, _ = build(
        tmp_path,
        "COORDINATE d = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];\nd.Y = 10.0;\nd.ANGLE_1 = 7.0;\n"
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = d.Y, ymax = d.ANGLE_1, nbase = 1);\n",
    )
    assert model.get_item("R").primitive.surface_area() == pytest.approx(70.0)


def test_an_optical_edited_after_use_reaches_its_shells(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "OPTICAL O;\nDEFINE_OPTICAL(optical = O, ir_emiss = 0.8, solar_absorb = 0.3);\n"
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase = 1, opt1 = O);\n"
        "O.IR_EMISS = 0.4;\n",
    )
    optical = model.get_item("R").thermal_mesh.side1_optical
    assert optical is not None
    assert optical.emissivity_ir == pytest.approx(0.4)
    assert not diagnostics.codes()


@pytest.mark.parametrize("value", ['"wide"', "[1.0, 2.0]"])
def test_a_part_given_something_else_than_a_number_is_refused_and_the_read_goes_on(
    tmp_path: Path, value: str
) -> None:
    model, diagnostics = build(
        tmp_path,
        f"POINT p = [0.0, 0.0, 0.0];\np.X = {value};\n"
        "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase = 1);\n",
    )
    assert diagnostics.codes() == {"ERG_BAD_VALUE"}
    assert model.get_item("R").primitive.surface_area() == pytest.approx(1.0)


def test_an_attribute_a_value_does_not_have_is_reported(tmp_path: Path) -> None:
    _, diagnostics = build(tmp_path, "REAL r = 1.0;\nr.WIDTH = 2.0;\n")
    assert diagnostics.codes() == {"ERG_ATTRIBUTE_TARGET"}


@pytest.mark.parametrize("edit", ["S.XMAX = 0.4;", "S.POINT2 = [0.4, 0.0, 0.0];"])
def test_a_shape_edited_after_it_was_built_is_reported(tmp_path: Path, edit: str) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY S;\nS = SHELL_SCS_RECTANGLE(xmax = 0.2, ymax = 0.4, nbase = 1);\n" + edit,
    )
    assert diagnostics.codes() == {"ERG_SHAPE_EDIT"}
    assert model.get_item("S").primitive.surface_area() == pytest.approx(0.08)


def test_an_attribute_of_a_built_shell_is_still_applied(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY S;\nS = SHELL_SCS_RECTANGLE(xmax = 0.2, ymax = 0.4, nbase = 1);\nS.NBASE1 = 7;\n",
    )
    assert model.get_item("S").thermal_mesh.node1_start == 7
    assert not diagnostics.codes()
