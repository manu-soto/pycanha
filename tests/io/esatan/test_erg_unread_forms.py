"""Valid geometry-file statements this reader does not apply, refused by name.

Each used to be read as something else, in silence.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from pycanha.gmm import GeometryModel

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector

_PLATE = "GEOMETRY B;\nB = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase = 1);\n"


def build(tmp_path: Path, body: str) -> tuple[GeometryModel, DiagnosticCollector]:
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{body}\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    return model, model.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)


def translation(model: GeometryModel, name: str) -> list[float]:
    return list(np.asarray(model.get_item(name).transform.translation))


def test_a_moved_copy_is_built_and_the_original_stays(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, _PLATE + "GEOMETRY A;\nA = TRANSLATE(object_name = B, x_dist = 1.0);\n"
    )
    # Nothing names either, so both are parts of the model.
    assert diagnostics.codes() == {"ERG_MULTIPLE_ROOTS"}
    assert translation(model, "A") == pytest.approx([1.0, 0.0, 0.0])
    assert translation(model, "B") == pytest.approx([0.0, 0.0, 0.0])


def test_a_transformation_of_a_configuration_leaves_the_nominal_placement(
    tmp_path: Path,
) -> None:
    model, diagnostics = build(
        tmp_path,
        _PLATE + 'B = TRANSLATE(object_name = B, x_dist = 1.0, configuration = "open");\n',
    )
    assert diagnostics.codes() == {"ERG_CONFIGURED_TRANSFORM"}
    assert translation(model, "B") == pytest.approx([0.0, 0.0, 0.0])


def test_a_property_where_a_number_is_due_is_reported(tmp_path: Path) -> None:
    _, diagnostics = build(
        tmp_path,
        "PROPERTY emissivity_table;\nOPTICAL O;\n"
        "DEFINE_OPTICAL(optical = O, ir_emiss = emissivity_table, solar_absorb = 0.3);\n"
        + _PLATE
        + "PROPERTY angle_table;\nB = ROTATE(object_name = B, z_ang = angle_table);\n",
    )
    notes = [note.message for note in diagnostics if note.code == "ERG_PROPERTY_VALUE"]
    assert len(notes) == 2
    assert "ir_emiss" in notes[0]
    assert "z_ang" in notes[1]


def test_a_solid_is_refused_by_name_and_what_names_it_goes_on(tmp_path: Path) -> None:
    """A solid is not read as a value: refused where defined, skipped where used."""
    model, diagnostics = build(
        tmp_path,
        _PLATE + "GEOMETRY S;\nS = SOLID_CYLINDER_POINTS(point1 = [0.0, 0.0, 0.0], "
        "point2 = [0.0, 0.0, 0.2], point3 = [0.1, 0.0, 0.0]);\n"
        "S = TRANSLATE(object_name = S, x_dist = 1.0);\nM = B + S;\n",
    )
    # Refused where defined, kept as a record (the summary), skipped where moved and used.
    assert diagnostics.codes() == {
        "ERG_UNSUPPORTED_CONSTRUCT",
        "ERG_NOT_IMPLEMENTED",
        "ERG_SKIPPED_OPERAND",
        "ERG_SKIPPED_TRANSFORM",
    }
    assert [g.name for g in model.children_recursive() if g.name in {"B", "S"}] == ["B"]


def test_a_matrix_of_geometries_is_refused_by_name(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "GEOMETRY parts[2, 2];\n"
        "parts[1, 1] = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = 1);\n",
    )
    assert diagnostics.codes() == {"ERG_GEOMETRY_VECTOR"}
    assert list(model.children_recursive()) == []
