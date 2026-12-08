"""A shell given a REAL or a POINT by name follows the variable's later values.

The geometry language binds such an argument to the variable, not to the value
it had: assigning the variable again, after the shell is built, changes the
shell.  A node number taken from an INTEGER, a placement and an expression are
fixed where they are written.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from pycanha.gmm import GeometryItem, GeometryModel

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector


def build(tmp_path: Path, body: str) -> tuple[GeometryModel, DiagnosticCollector]:
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{body}\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    return model, model.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)


def rectangle(name: str, corner: str = "[0.4, 0.0, 0.0]", **extra: str) -> str:
    attributes = "".join(f", {key} = {value}" for key, value in extra.items())
    return (
        f"GEOMETRY {name};\n{name} = SHELL_RECTANGLE(point1 = [0.0, 0.0, 0.0], point2 = {corner}, "
        f"point4 = [0.0, 0.5, 0.0], nbase1 = 7, nbase2 = 8{attributes});\n"
    )


def item(model: GeometryModel, name: str = "P") -> GeometryItem:
    found = next(g for g in model.children_recursive() if g.name == name)
    assert isinstance(found, GeometryItem)
    return found


def thickness(model: GeometryModel) -> float:
    mesh = item(model).thermal_mesh
    return float(mesh.side1_thick + mesh.side2_thick)


def test_a_thickness_given_by_name_follows_a_later_value(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, "REAL t = 0.002;\n" + rectangle("P", thick="t") + "t = 0.006;\nM = P;"
    )
    assert thickness(model) == pytest.approx(0.006)
    assert "ERG_REBOUND_VARIABLE" not in diagnostics.codes()
    assert "ERG_FOLLOWED_VARIABLE" in diagnostics.codes()


def test_a_corner_given_by_name_follows_the_point_and_its_parts(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "POINT c = [0.4, 0.0, 0.0];\n"
        + rectangle("P", corner="c")
        + "c = [0.8, 0.0, 0.0];\nM = P;",
    )
    assert item(model).primitive.surface_area() == pytest.approx(0.8 * 0.5)
    model, _ = build(
        tmp_path, "POINT c = [0.4, 0.0, 0.0];\n" + rectangle("P", corner="c") + "c.X = 0.2;\nM = P;"
    )
    assert item(model).primitive.surface_area() == pytest.approx(0.2 * 0.5)


def test_node_numbers_placements_and_expressions_are_fixed_where_written(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "INTEGER nb = 30;\nREAL dx = 1.0;\nREAL w = 0.4;\n"
        "GEOMETRY P;\nP = SHELL_RECTANGLE(point1 = [0.0, 0.0, 0.0], point2 = [2.0 * w, 0.0, 0.0], "
        "point4 = [0.0, 0.5, 0.0], nbase1 = nb, nbase2 = nb);\n"
        "P = TRANSLATE(object_name = P, x_dist = dx);\n"
        "nb = 40;\ndx = 3.0;\nw = 0.1;\nM = P;",
    )
    plate = item(model)
    assert plate.thermal_mesh.node1_start == 30
    assert np.asarray(plate.transform.translation)[0] == pytest.approx(1.0)
    assert plate.primitive.surface_area() == pytest.approx(0.8 * 0.5)
    # Only the expression is one the source format would have followed.
    assert [d.message.split("'")[1] for d in diagnostics if d.code == "ERG_REBOUND_VARIABLE"] == [
        "w"
    ]


def test_an_attribute_set_on_the_shell_stops_following(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "REAL t = 0.002;\n" + rectangle("P", thick="t") + "P.thick = 0.004;\nt = 0.009;\nM = P;",
    )
    assert thickness(model) == pytest.approx(0.004)


def test_a_value_that_makes_no_shape_is_refused_and_the_shape_kept(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "POINT c = [0.4, 0.0, 0.0];\n"
        + rectangle("P", corner="c")
        + "c = [0.0, 0.0, 0.0];\nM = P;",
    )
    assert item(model).primitive.surface_area() == pytest.approx(0.4 * 0.5)
    assert "ERG_BAD_PRIMITIVE" in diagnostics.codes()
