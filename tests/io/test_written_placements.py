"""Both geometry writers bake the placements of nested groups into the points they write."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from pycanha.gmm import (
    CoordinateTransformation,
    GeometryGroup,
    GeometryGroupCutted,
    GeometryItem,
    GeometryModel,
    ThermalMesh,
)
from pycanha.gmm.materials import OpticalMaterial
from pycanha.gmm.primitives import Cylinder, Rectangle

if TYPE_CHECKING:
    from pathlib import Path


def quiet(_note: object) -> None:
    """The notes a writer or a reader makes are not what is tested here."""


def nodes(model: GeometryModel) -> dict[int, tuple[float, np.ndarray]]:
    """Each side-1 node's area and centre in the model's frame, from the cut mesh."""
    mesh = model.mesh
    corners = np.asarray(mesh.vertices, dtype=float)[np.asarray(mesh.triangles, dtype=np.int64)]
    area = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    faces = np.asarray(mesh.face_ids, dtype=np.int64)
    owner = np.asarray(mesh.node_numbers, dtype=np.int64)[faces - faces % 2]
    centres = corners.mean(axis=1)
    return {
        int(node): (
            float(area[owner == node].sum()),
            np.average(centres[owner == node], axis=0, weights=area[owner == node]),
        )
        for node in np.unique(owner)
    }


def nested_model() -> GeometryModel:
    """A drilled plate: item, cut group and group each with a placement of its own."""
    mesh = ThermalMesh([0.0, 0.5, 1.0], [0.0, 1.0])
    paint = OpticalMaterial("Paint", [0.8, 0.0, 0.0, 0.3, 0.0, 0.0])
    mesh.side1_optical = paint
    mesh.side2_optical = paint
    mesh.node1_start, mesh.node1_step = 1, 1
    mesh.node2_start, mesh.node2_step = 11, 1
    plate = GeometryItem(
        "PLATE",
        Rectangle([0, 0, 0], [1, 0, 0], [0, 1, 0]),
        mesh,
        CoordinateTransformation.from_translation([0.0, 0.3, 0.0]),
    )
    drill = GeometryItem(
        "DRILL",
        Cylinder([0, 0, -1], [0, 0, 1], [1, 0, -1], 0.2, 0.0, 2.0 * math.pi),
        ThermalMesh(),
        CoordinateTransformation.from_translation([0.25, 0.8, 0.0]),
    )
    drilled = GeometryGroupCutted(
        "DRILLED", [plate], [drill], CoordinateTransformation.from_translation([2.0, 0.0, 0.0])
    )
    quarter_turn = CoordinateTransformation([0.0, 0.0, 5.0], [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    model = GeometryModel("NESTED")
    model.add(GeometryGroup("TURNED", [drilled], quarter_turn))
    return model


@pytest.mark.parametrize("form", ["esatan_erg", "steptas"])
def test_nested_placements_survive_a_write(tmp_path: Path, form: str) -> None:
    """Composed the other way round, a plate moved and then turned with its group was written as
    turned and then moved: elsewhere, and beside the hole that a cutter makes in it."""
    model = nested_model()
    before = nodes(model)
    # By hand: node 2 has no hole; its centre (0.75, 0.5) goes to (2.75, 0.8), turned a quarter.
    assert before[2][0] == pytest.approx(0.5)
    np.testing.assert_allclose(before[2][1], [-0.8, 2.75, 5.0], atol=1e-4)
    assert before[1][0] == pytest.approx(0.5 - math.pi * 0.2**2, abs=5e-3)

    file = tmp_path / "nested"
    getattr(model.io, f"write_{form}")(file, on_diagnostic=quiet)
    back = GeometryModel("BACK")
    getattr(back.io, f"read_{form}")(file, on_diagnostic=quiet)
    after = nodes(back)
    for node in (1, 2):
        assert after[node][0] == pytest.approx(before[node][0], rel=1e-3)
        np.testing.assert_allclose(after[node][1], before[node][1], atol=1e-3)
