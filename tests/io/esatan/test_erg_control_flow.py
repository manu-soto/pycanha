"""Control flow and DELETE in a geometry file: the statements run as the language runs them."""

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


def plate(name: str, width: str = "1.0", nbase: str = "1") -> str:
    # Both sides numbered, so that no automatic numbering is reported.
    return (
        f"{name} = SHELL_SCS_RECTANGLE(xmax = {width}, ymax = 1.0, "
        f"nbase1 = {nbase}, nbase2 = 1000 + {nbase});\n"
    )


def items(model: GeometryModel) -> dict[str, GeometryItem]:
    return {g.name: g for g in model.children_recursive() if isinstance(g, GeometryItem)}


def test_an_if_builds_the_branch_its_test_selects(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "INTEGER flag = 2;\nGEOMETRY T;\nGEOMETRY M;\n"
        "IF (flag == 1) THEN\n"
        + plate("T", "0.5", "11")
        + "ELSE\n"
        + plate("T", "0.25", "12")
        + "END_IF\nM = T;",
    )
    mesh = items(model)["T"].thermal_mesh
    assert mesh.node1_start == 12
    assert items(model)["T"].primitive.surface_area() == pytest.approx(0.25)
    assert not diagnostics.codes()


def test_a_for_loop_runs_its_body_once_per_iteration(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "INTEGER i;\nGEOMETRY P;\n" + plate("P") + "FOR (i = 1; i <= 3; i = EVAL(i + 1))\n"
        "  P = TRANSLATE(object_name = P, x_dist = 0.5);\n"
        "END_FOR\nGEOMETRY M;\nM = P;",
    )
    translation = np.asarray(items(model)["P"].transform.translation)
    assert translation == pytest.approx([1.5, 0.0, 0.0])
    # The counter changes on every pass, and nothing is built from it.
    assert not diagnostics.codes()


def test_a_shell_assigned_in_a_loop_holds_its_last_definition(tmp_path: Path) -> None:
    """Each iteration gives S a new value; the model takes the one S has at the end."""
    model, diagnostics = build(
        tmp_path,
        "INTEGER i;\nGEOMETRY S;\n"
        "FOR (i = 1; i <= 3; i = EVAL(i + 1))\n"
        + plate("S", "REAL(i) * 0.1", "100 * i")
        + "END_FOR\n"
        "GEOMETRY M;\nM = S;",
    )
    assert list(items(model)) == ["S"]
    assert items(model)["S"].thermal_mesh.node1_start == 300
    assert items(model)["S"].primitive.surface_area() == pytest.approx(0.3)
    assert not diagnostics.codes()


def test_while_and_repeat_loops_run_until_their_tests_say(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "REAL w = 0.0;\nINTEGER k = 0;\n"
        "WHILE (k < 4) w = EVAL(w) + 0.25; k = EVAL(k + 1); END_WHILE\n"
        "REPEAT w = EVAL(w) + 0.5; UNTIL (w > 1.2) END_REPEAT\n"
        "GEOMETRY P;\n" + plate("P", "w") + "GEOMETRY M;\nM = P;",
    )
    assert items(model)["P"].primitive.surface_area() == pytest.approx(1.5)
    assert not diagnostics.codes()


def test_a_sum_given_to_a_number_is_arithmetic(tmp_path: Path) -> None:
    """``b = a + 0.25`` on a REAL is a number, not a combination of geometries."""
    model, diagnostics = build(
        tmp_path,
        "REAL a = 0.5;\nREAL b;\nb = a + 0.25;\nGEOMETRY P;\n"
        + plate("P", "b")
        + "GEOMETRY M;\nM = P;",
    )
    assert items(model)["P"].primitive.surface_area() == pytest.approx(0.75)
    assert not diagnostics.codes()


def test_a_declaration_inside_a_construct_is_refused(tmp_path: Path) -> None:
    _, diagnostics = build(tmp_path, "IF (TRUE) THEN\n  REAL inside = 1.0;\nEND_IF")
    assert diagnostics.codes() == {"ERG_DECLARATION_IN_BLOCK"}


def test_a_real_changed_after_a_shell_used_it_is_reported(tmp_path: Path) -> None:
    """A shell follows a later REAL; this reader keeps the first value and says so.

    A node number taken from an INTEGER is not followed, so changing it is not
    reported.
    """
    model, diagnostics = build(
        tmp_path,
        "REAL w = 0.5;\nINTEGER base = 7;\nGEOMETRY P;\n"
        + plate("P", "w", "base")
        + "w = 0.75;\nbase = 9;\nGEOMETRY M;\nM = P;",
    )
    assert items(model)["P"].primitive.surface_area() == pytest.approx(0.5)
    assert items(model)["P"].thermal_mesh.node1_start == 7
    assert [d.message.split("'")[1] for d in diagnostics] == ["w"]
    assert diagnostics.codes() == {"ERG_REBOUND_VARIABLE"}


def test_a_deleted_name_can_be_declared_again(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "REAL a = 1.0;\nDELETE a;\nREAL a = 2.0;\n"
        "GEOMETRY Q;\n"
        + plate("Q", "a")
        + "DELETE Q;\nGEOMETRY Q;\n"
        + plate("Q", "0.5")
        + "GEOMETRY M;\nM = Q;",
    )
    assert items(model)["Q"].primitive.surface_area() == pytest.approx(0.5)
    assert not diagnostics.codes()


def test_deleting_a_symbol_that_does_not_exist_is_reported(tmp_path: Path) -> None:
    _, diagnostics = build(tmp_path, "DELETE nothing_here;")
    assert diagnostics.codes() == {"ERG_DELETE_TARGET"}


def test_deleting_one_element_is_reported_and_keeps_the_array(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "REAL widths[2] = {0.5, 0.75};\nDELETE widths[1];\nGEOMETRY P;\n"
        + plate("P", "widths[1]")
        + "GEOMETRY M;\nM = P;",
    )
    assert diagnostics.codes() == {"ERG_DELETE_ELEMENT"}
    assert items(model)["P"].primitive.surface_area() == pytest.approx(0.5)
