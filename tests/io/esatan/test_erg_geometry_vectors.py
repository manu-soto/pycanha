"""Vectors of geometries: ``GEOMETRY c[3];`` and its elements ``c[1]`` to ``c[3]``.

Each element is a geometry of its own, named in the model as the source model
labels it, with the subscript evaluated where the statement runs.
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


def plate(target: str, base: str, z: str = "0.0") -> str:
    return (
        f"{target} = SHELL_RECTANGLE(point1 = [0.0, 0.0, {z}], point2 = [0.5, 0.0, {z}], "
        f"point4 = [0.0, 0.5, {z}], nbase1 = {base}, nbase2 = {base});\n"
    )


def items(model: GeometryModel) -> dict[str, GeometryItem]:
    return {g.name: g for g in model.children_recursive() if isinstance(g, GeometryItem)}


def test_each_element_is_a_geometry_named_with_its_subscript(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY c[3];\n"
        + plate("c[1]", "1", "1.0")
        + plate("c[2]", "2", "2.0")
        + plate("c[3]", "3", "3.0")
        + "M = c[1] + c[2] + c[3];",
    )
    built = items(model)
    assert sorted(built) == ["c[1]", "c[2]", "c[3]"]
    assert built["c[2]"].thermal_mesh.node1_start == 2
    assert not diagnostics.codes()


def test_a_subscript_is_evaluated_where_the_statement_runs(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "INTEGER i;\nGEOMETRY c[2];\n"
        "FOR (i = 1; i <= 2; i = EVAL(i + 1))\n"
        + plate("c[i]", "10 * i")
        + "  c[i] = TRANSLATE(object_name = c[i], z_dist = REAL(i));\n"
        "END_FOR\nM = c[1] + c[2];",
    )
    built = items(model)
    assert [built[name].thermal_mesh.node1_start for name in ("c[1]", "c[2]")] == [10, 20]
    assert np.asarray(built["c[2]"].transform.translation)[2] == pytest.approx(2.0)
    assert not diagnostics.codes()


def test_an_element_outside_the_vector_is_refused(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, "GEOMETRY c[2];\n" + plate("c[3]", "3") + plate("c[1]", "1") + "M = c[1];"
    )
    assert sorted(items(model)) == ["c[1]"]
    assert diagnostics.codes() == {"ERG_ARRAY_INDEX_RANGE"}


def test_an_element_can_be_deleted_and_defined_again(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY c[2];\n"
        + plate("c[1]", "1")
        + "DELETE c[1];\n"
        + plate("c[1]", "5")
        + plate("c[2]", "2")
        + "M = c[1] + c[2];",
    )
    assert items(model)["c[1]"].thermal_mesh.node1_start == 5
    assert "ERG_DELETE_ELEMENT" not in diagnostics.codes()
