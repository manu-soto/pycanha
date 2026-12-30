"""Node-number steps per parametric direction: ``ndelta<side>_<direction>``.

Without a direction-2 step of its own, a surface numbers its second direction
after the nodes of the first (the consecutive rule).  A step of its own along
direction 2 needs a thermal mesh that can hold one; the tests for that are
skipped on a core without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pycanha_core as pcc
import pytest

from pycanha.gmm import GeometryItem, GeometryModel

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector

needs_row_steps = pytest.mark.skipif(
    not hasattr(pcc.gmm.ThermalMesh, "node1_dir2_step"),
    reason="this core's thermal mesh has no direction-2 node step",
)


def build(tmp_path: Path, body: str) -> tuple[GeometryModel, DiagnosticCollector]:
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{body}\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    return model, model.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)


def plate(steps: str, cells: tuple[int, int] = (3, 2)) -> str:
    return (
        "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 0.6, ymax = 0.4, "
        f"nodes1 = {cells[0]}, nodes2 = {cells[1]}, nbase1 = 50, nbase2 = 900, {steps});\nM = P;"
    )


def numbers(item: pcc.gmm.GeometryItem | None, side: int = 1) -> list[list[int]]:
    """Node numbers row by row: direction 1 along a row, direction 2 down the rows."""
    assert item is not None
    mesh = item.thermal_mesh
    cells1, cells2 = len(mesh.dir1_mesh) - 1, len(mesh.dir2_mesh) - 1
    return [[mesh.node_of(i, j, side) for i in range(cells1)] for j in range(cells2)]


def test_an_unset_direction_two_step_continues_after_direction_one(tmp_path: Path) -> None:
    model, diagnostics = build(tmp_path, plate("ndelta1_1 = 4"))
    assert numbers(model.get_item("P")) == [[50, 54, 58], [62, 66, 70]]
    assert "ERG_PER_DIRECTION_NDELTA" not in diagnostics.codes()


def test_a_direction_two_step_equal_to_the_consecutive_one_is_not_reported(
    tmp_path: Path,
) -> None:
    model, diagnostics = build(tmp_path, plate("ndelta1_1 = 2, ndelta1_2 = 6"))
    assert numbers(model.get_item("P")) == [[50, 52, 54], [56, 58, 60]]
    assert "ERG_PER_DIRECTION_NDELTA" not in diagnostics.codes()


def test_a_direction_two_step_alone_leaves_direction_one_at_one(tmp_path: Path) -> None:
    model, _ = build(tmp_path, plate("ndelta1_2 = 3"))
    assert numbers(model.get_item("P")) == [[50, 51, 52], [53, 54, 55]]


@needs_row_steps
def test_each_direction_takes_its_own_step(tmp_path: Path) -> None:
    model, diagnostics = build(tmp_path, plate("ndelta1_1 = 1, ndelta1_2 = 10"))
    assert numbers(model.get_item("P")) == [[50, 51, 52], [60, 61, 62]]
    assert "ERG_PER_DIRECTION_NDELTA" not in diagnostics.codes()


@needs_row_steps
def test_a_zero_step_along_direction_one_gives_one_node_per_row(tmp_path: Path) -> None:
    model, _ = build(tmp_path, plate("ndelta1_1 = 0, ndelta1_2 = 1"))
    assert numbers(model.get_item("P")) == [[50, 50, 50], [51, 51, 51]]


@needs_row_steps
def test_a_box_steps_each_face_along_the_box_directions_it_spans(tmp_path: Path) -> None:
    """Faces in the box's order, each after the previous one's rows.

    The box is 2 x 1 x 1 with two cells per direction and steps 1 / 10 / 100
    along point2, point3 and point4: a face spanning directions a and b steps
    by those two, and starts after the previous face's two rows of its own
    direction-2 step.  A face whose direction runs backwards counts that way.
    """
    model, _ = build(
        tmp_path,
        "GEOMETRY B;\nB = SHELL_BOX(point1 = [0.0, 0.0, 0.0], point2 = [2.0, 0.0, 0.0], "
        "point3 = [0.0, 1.0, 0.0], point4 = [0.0, 0.0, 1.0], nodes1 = 2, nodes2 = 2, nodes3 = 2, "
        "nbase1 = 500, ndelta1_1 = 1, ndelta1_2 = 10, ndelta1_3 = 100);\nM = B;",
    )
    faces = {g.name: g for g in model.children_recursive() if isinstance(g, GeometryItem)}
    starts = [500, 520, 720, 920, 1120, 1320]
    steps = [(1, 10), (1, 100), (10, 100), (1, 100), (10, 100), (1, 10)]
    for index, (start, (along, across)) in enumerate(zip(starts, steps, strict=True)):
        face = faces[f"B_face{index + 1}"]
        expected = [[start, start + along], [start + across, start + across + along]]
        assert numbers(face) == expected, face.name
