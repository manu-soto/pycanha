"""``DEFINE_GEOMETRY_ATTRIBUTES(geometry, faces = {k}, optical)``: one face side's optical.

Face k is the face pair ceil(k / 2), direction 1 fastest: an odd k is its side
1, an even k its side 2, and only that side takes the optical material.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pycanha_core as pcc
import pytest

from pycanha.gmm import GeometryModel

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector

pytestmark = pytest.mark.skipif(
    not hasattr(pcc.gmm.ThermalMesh, "set_face_optical"),
    reason="this core's meshes hold no optical per face",
)

_BODY = (
    "OPTICAL PAINT;\nDEFINE_OPTICAL (optical = PAINT, ir_emiss = 0.8, solar_absorb = 0.3);\n"
    "OPTICAL GOLD;\nDEFINE_OPTICAL (optical = GOLD, ir_emiss = 0.03, solar_absorb = 0.25);\n"
    "GEOMETRY R;\nR = SHELL_SCS_RECTANGLE(xmax = 0.9, ymax = 0.4, nodes1 = 3, nodes2 = 2, "
    "nbase1 = 1, nbase2 = 11, opt1 = PAINT, opt2 = PAINT);\n"
)


def build(tmp_path: Path, body: str) -> tuple[GeometryModel, DiagnosticCollector]:
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{_BODY}{body}\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    return model, model.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)


def test_odd_faces_are_side_one_and_even_faces_side_two(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path,
        "DEFINE_GEOMETRY_ATTRIBUTES(geometry = R, faces = {2}, optical = GOLD);\n"
        "DEFINE_GEOMETRY_ATTRIBUTES(geometry = R, faces = {5, 11}, optical = GOLD);\n",
    )
    mesh = model.get_item("R").thermal_mesh
    gold = {(0, 2), (2, 1), (5, 1)}
    for face_pair in range(6):
        for side in (1, 2):
            expected = "GOLD" if (face_pair, side) in gold else "PAINT"
            assert mesh.get_face_optical(face_pair, side).name == expected, (face_pair, side)
    assert mesh.side1_optical.name == "PAINT"
    assert "ERG_ATTRIBUTE_SELECTION" not in diagnostics.codes()


def test_a_face_outside_the_surface_is_refused(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, "DEFINE_GEOMETRY_ATTRIBUTES(geometry = R, faces = {13}, optical = GOLD);\n"
    )
    assert model.get_item("R").thermal_mesh.num_face_opticals == 0
    assert "ERG_FACE_SELECTION" in diagnostics.codes()


def test_a_face_selection_of_another_attribute_is_still_refused(tmp_path: Path) -> None:
    _, diagnostics = build(
        tmp_path,
        'DEFINE_GEOMETRY_ATTRIBUTES(geometry = R, faces = {1}, criticality = "HIGH");\n',
    )
    assert "ERG_ATTRIBUTE_SELECTION" in diagnostics.codes()
