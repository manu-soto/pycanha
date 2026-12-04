"""Typed values in a geometry file: integer arithmetic, mismatched types, values never given."""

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
    path.write_text(f"BEGIN_MODEL M\n{body}\nGEOMETRY M;\nM = P;\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    return model, model.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)


_PLATE = "GEOMETRY P;\nP = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase = {nbase});\n"


def test_an_integer_division_truncates(tmp_path: Path) -> None:
    model, diagnostics = build(tmp_path, "INTEGER n = 7 / 2;\n" + _PLATE.format(nbase="10 + n"))
    assert model.get_item("P").thermal_mesh.node1_start == 13
    assert not diagnostics.codes()


def test_an_integer_given_to_a_real_is_refused_and_leaves_it_unset(tmp_path: Path) -> None:
    """``REAL r = 7 / 2`` is refused, and so is every later read of r."""
    model, diagnostics = build(
        tmp_path,
        "REAL r = 7 / 2;\n"
        + _PLATE.format(nbase="1")
        + "P = TRANSLATE(object_name = P, x_dist = r);\n",
    )
    assert diagnostics.codes() == {"ERG_VALUE_TYPE", "ERG_UNASSIGNED_VALUE"}
    assert list(np.asarray(model.get_item("P").transform.translation)) == pytest.approx([0, 0, 0])


def test_a_value_never_given_is_refused_where_it_is_read(tmp_path: Path) -> None:
    _, diagnostics = build(
        tmp_path,
        "REAL a;\nREAL c = 2.0;\n"
        + _PLATE.format(nbase="1")
        + "P = TRANSLATE(object_name = P, x_dist = a, y_dist = c);\n",
    )
    assert diagnostics.codes() == {"ERG_UNASSIGNED_VALUE"}
    (note,) = diagnostics
    assert note.message.startswith("a ")
