"""An edit of one attribute leaves the others as the shell was given them.

``X.NBASE1 = n;``, ``SET_ATTRIBUTE_RECURSIVE`` and ``DEFINE_GEOMETRY_ATTRIBUTES``
set what they name, and the shell is then what its definition would make with
that value in it.  The reference of every case is that definition, and each of
them is what ESATAN-TMS 2026 gave the nodes and capacities of when asked.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from pycanha.gmm import GeometryItem, GeometryModel

if TYPE_CHECKING:
    from pathlib import Path

_BULKS = "".join(
    f"BULK {name};\n{name} = [{density}, 1.0, 1.0];\n"
    for name, density in (("One", 1.0), ("Two", 2.0), ("Five", 5.0))
)

#: What a shell is given: divisions, numbers and composition.
_GIVEN = {
    "nodes1": "3",
    "nodes2": "2",
    "nbase1": "10",
    "nbase2": "5010",
    "ndelta1": "10",
    "ndelta2": "10",
    "composition": '"SINGLE"',
    "bulk": "One",
    "thick": "0.1",
}
_STEPS = {"ndelta1_1": "1", "ndelta1_2": "100"}
_DUAL = {
    "composition": '"DUAL"',
    "bulk1": "One",
    "thick1": "0.1",
    "bulk2": "Two",
    "thick2": "0.2",
}
_BOX = {"nbase1": "10", "nbase2": "5010", "composition": '"SINGLE"', "bulk": "One", "thick": "0.1"}
_BOX_STEPS = {"nodes1": "2", "nodes2": "2", "nodes3": "2", "ndelta1_3": "100", "ndelta1_2": "10"}

_PLATE_CALL = "SHELL_SCS_RECTANGLE(xmax = 3.0, ymax = 2.0"
_BOX_CALL = "SHELL_SCS_BOX(xmax = 1.0, ymax = 2.0, height = 3.0"


_COPY = "GEOMETRY X;\nX = TRANSLATE(object_name = S, x_dist = 5.0);\n"


def _statement(call: str, given: dict[str, str]) -> str:
    return f"GEOMETRY X;\nX = {call}, {', '.join(f'{k} = {v}' for k, v in given.items())});\n"


def _named(name: str, body: str) -> str:
    return re.sub(r"\bX\b", name, body)


def _read(tmp_path: Path, body: str) -> dict[str, tuple[Any, ...]]:
    """Every shell of the model: its cuts, node numbers and composition."""
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{_BULKS}{body}M = X;\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    model.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)
    shells: dict[str, tuple[Any, ...]] = {}
    for item in model.children_recursive():
        if not isinstance(item, GeometryItem):
            continue
        mesh = item.thermal_mesh
        cells = range(len(mesh.dir1_mesh) - 1), range(len(mesh.dir2_mesh) - 1)
        materials = [mesh.side1_material, mesh.side2_material]
        shells[item.name] = (
            tuple(np.round(mesh.dir1_mesh, 9)),
            tuple(np.round(mesh.dir2_mesh, 9)),
            [[mesh.node_of(i, j, side) for i in cells[0]] for side in (1, 2) for j in cells[1]],
            [None if material is None else material.name for material in materials],
            (round(mesh.side1_thick, 9), round(mesh.side2_thick, 9)),
        )
    return shells


@pytest.mark.parametrize(
    ("given", "edit", "same_as"),
    [
        # A first number keeps the steps, and a step the first number.
        ({}, "X.NBASE1 = 1000;", {"nbase1": "1000"}),
        ({}, "X.NDELTA1 = 5;", {"ndelta1": "5"}),
        # One step for the side is its first direction's.
        (_STEPS, "X.NDELTA1 = 5;", {"ndelta1_1": "5"}),
        (_STEPS, "X.NDELTA1_1 = 2;", {"ndelta1_1": "2"}),
        (_STEPS, "X.NBASE1 = 4000;", {"nbase1": "4000"}),
        (_STEPS, "X.NDELTA1_2 = 3;", {"ndelta1_2": "3"}),
        # A ratio keeps the number of divisions; the numbers run over the new ones.
        ({}, "X.RATIO1 = 2.0;", {"ratio1": "2.0"}),
        ({"ratio1": "2.0"}, "X.NODES1 = 4;", {"nodes1": "4", "ratio1": "2.0"}),
        (_STEPS, "X.NODES1 = 4;", {"nodes1": "4"}),
        ({"ndelta1_1": "1", "ndelta1_2": "3"}, "X.NODES1 = 4;", {"nodes1": "4"}),
        # One side of a shell of two layers.
        (_DUAL, "X.THICK2 = 0.4;", {"thick2": "0.4"}),
        (_DUAL, "X.BULK1 = Five;", {"bulk1": "Five"}),
        # What the composition does not use changes nothing until it does.
        (_DUAL, "X.THICK = 0.8;", {}),
        (_DUAL, "X.BULK = Five;", {}),
        ({}, "X.THICK1 = 0.8;", {}),
        (_DUAL, 'X.THICK = 0.8; X.COMPOSITION = "SINGLE";', _GIVEN | {"thick": "0.8"}),
        ({k: v for k, v in _DUAL.items() if k[-1] in "12"}, 'X.COMPOSITION = "DUAL";', _DUAL),
        # The statements read the same way.
        ({}, "SET_ATTRIBUTE_RECURSIVE(geometry = X, nbase1 = 1000);", {"nbase1": "1000"}),
        ({}, "SET_ATTRIBUTE_RECURSIVE(geometry = X, ratio1 = 2.0);", {"ratio1": "2.0"}),
        (_DUAL, "SET_ATTRIBUTE_RECURSIVE(geometry = X, thick2 = 0.4);", {"thick2": "0.4"}),
        ({}, "DEFINE_GEOMETRY_ATTRIBUTES(geometry = X, ratio1 = 2.0);", {"ratio1": "2.0"}),
        (
            {},
            "DEFINE_GEOMETRY_ATTRIBUTES(geometry = X, shell_surfaces = {1}, nbase = 1000);",
            {"nbase1": "1000"},
        ),
        (
            {},
            "DEFINE_GEOMETRY_ATTRIBUTES(geometry = X, shell_surfaces = {1}, ndelta = 5);",
            {"ndelta1": "5"},
        ),
        # One edit after another.
        ({}, "X.NBASE1 = 1000; X.NDELTA1 = 5; X.NODES1 = 2; X.RATIO1 = 3.0;",
         {"nbase1": "1000", "ndelta1": "5", "nodes1": "2", "ratio1": "3.0"}),
    ],
)  # fmt: skip
def test_an_edit_of_a_shell_changes_what_it_names(
    tmp_path: Path, given: dict[str, str], edit: str, same_as: dict[str, str]
) -> None:
    given = _GIVEN | given
    edited = _read(tmp_path, _statement(_PLATE_CALL, given) + edit + "\n")
    assert edited == _read(tmp_path, _statement(_PLATE_CALL, given | same_as))


@pytest.mark.parametrize(
    ("given", "edit", "same_as"),
    [
        ({}, "X.NBASE1 = 1000;", {"nbase1": "1000"}),
        ({}, "X.NODES2 = 4;", {"nodes2": "4"}),
        ({}, "X.NDELTA1 = 5;", {"ndelta1": "5"}),
        ({"nodes1": "2"}, "X.RATIO1 = 2.0;", {"ratio1": "2.0"}),
        (_BOX_STEPS, "X.NBASE1 = 1000;", {"nbase1": "1000"}),
        (_BOX_STEPS, "X.NDELTA1_3 = 700;", {"ndelta1_3": "700"}),
        (_BOX_STEPS | {"nodes3": "1"}, "X.NODES3 = 2;", {"nodes3": "2"}),
        (_DUAL, "X.THICK2 = 0.4;", {"thick2": "0.4"}),
        ({}, "SET_ATTRIBUTE_RECURSIVE(geometry = X, nodes2 = 4);", {"nodes2": "4"}),
        (_BOX_STEPS, "SET_ATTRIBUTE_RECURSIVE(geometry = X, ndelta1_2 = 50);", {"ndelta1_2": "50"}),
        (
            _BOX_STEPS,
            "DEFINE_GEOMETRY_ATTRIBUTES(geometry = X, shell_surfaces = {1}, ndelta2 = 50);",
            {"ndelta1_2": "50"},
        ),
        (
            {},
            "DEFINE_GEOMETRY_ATTRIBUTES(geometry = X, shell_surfaces = {1}, nbase = 1000);",
            {"nbase1": "1000"},
        ),
    ],
)
def test_an_edit_of_a_box_is_of_the_box(
    tmp_path: Path, given: dict[str, str], edit: str, same_as: dict[str, str]
) -> None:
    """Applied to each face as to a shell, a first number put the six faces on one node."""
    given = _BOX | given
    edited = _read(tmp_path, _statement(_BOX_CALL, given) + edit + "\n")
    assert len(edited) == 6
    assert edited == _read(tmp_path, _statement(_BOX_CALL, given | same_as))


def test_divisions_given_by_position_become_regular_with_their_number(tmp_path: Path) -> None:
    given = {k: v for k, v in _GIVEN.items() if k != "nodes1"}
    positions = {"meshType1": '"positions"', "meshPositions1": "{0.2, 0.6}"}
    edited = _read(tmp_path, _statement(_PLATE_CALL, given | positions) + "X.NODES1 = 4;\n")
    assert edited == _read(tmp_path, _statement(_PLATE_CALL, given | {"nodes1": "4"}))
    # A ratio is of regular divisions, which these still are not.
    kept = _read(tmp_path, _statement(_PLATE_CALL, given | positions) + "X.RATIO1 = 2.0;\n")
    assert kept == _read(tmp_path, _statement(_PLATE_CALL, given | positions))


@pytest.mark.parametrize("call", [_PLATE_CALL, _BOX_CALL])
def test_a_copy_and_a_new_name_keep_what_the_shell_was_given(tmp_path: Path, call: str) -> None:
    given = (_GIVEN if call == _PLATE_CALL else _BOX) | {"nodes2": "2"}
    reference = _read(tmp_path, _statement(call, given | {"nbase1": "1000"}))
    source = _named("S", _statement(call, given))
    copied = _read(tmp_path, source + _COPY + "X.NBASE1 = 1000;\n")
    assert list(copied.values()) == list(reference.values())
    # Another name for the same shell.
    named = _read(tmp_path, source + "GEOMETRY X;\nX = S;\nX.NBASE1 = 1000;\n")
    assert list(named.values()) == list(reference.values())
    renamed = _read(
        tmp_path, source + 'RENAME(old_name = "S", new_name = "X");\nX.NBASE1 = 1000;\n'
    )
    assert list(renamed.values()) == list(reference.values())


@pytest.mark.parametrize("edit", ["NBASE1 = 1000", "NODES2 = 2", "NDELTA1 = 3"])
def test_a_copy_of_a_box_without_a_face_is_edited_whole(tmp_path: Path, edit: str) -> None:
    """The face taken out counts in the numbers of the copy's others, as in the source's."""
    box = _statement(_BOX_CALL, _BOX) + 'REMOVE_FACE(face = "X:face1");\n'
    itself = _read(tmp_path, f"{box}X.{edit};\n")
    copied = _read(tmp_path, f"{_named('S', box)}{_COPY}X.{edit};\n")
    assert len(itself) == 5
    assert list(copied.values()) == list(itself.values())


@pytest.mark.parametrize(
    "become",
    [
        'RENAME(old_name = "S", new_name = "X");\n',
        _COPY,
    ],
)
def test_numbers_of_cells_follow_a_shell_to_its_copy_and_new_name(
    tmp_path: Path, become: str
) -> None:
    """Numbers set cell by cell stay when another attribute is edited."""
    cells = "".join(
        f"DEFINE_GEOMETRY_ATTRIBUTES(geometry = X, faces = {{{2 * cell + 1}}}, "
        f"nbase = {100 + 5 * cell});\n"
        for cell in range(6)
    )
    source = _statement(_PLATE_CALL, _GIVEN) + cells
    itself = _read(tmp_path, source + "X.RATIO1 = 2.0;\n")
    (shell,) = itself.values()
    assert shell[2][0] == [100, 105, 110]
    assert shell[2][1] == [115, 120, 125]
    other = _read(tmp_path, _named("S", source) + become + "X.RATIO1 = 2.0;\n")
    assert list(other.values()) == [shell]


def test_a_group_is_edited_solid_by_solid(tmp_path: Path) -> None:
    """Each box of a group keeps a sequence of its own, from the number it is given."""
    box = _statement(_BOX_CALL, _BOX)
    body = _named("A", box) + _named("B", box).replace("nbase1 = 10", "nbase1 = 500")
    group = body + "GEOMETRY X;\nX = A + B;\nSET_ATTRIBUTE_RECURSIVE(geometry = X, nodes2 = 4);\n"
    one = _read(tmp_path, _statement(_BOX_CALL, _BOX | {"nodes2": "4"}))
    two = _read(tmp_path, _statement(_BOX_CALL, _BOX | {"nodes2": "4", "nbase1": "500"}))
    assert list(_read(tmp_path, group).values()) == [*one.values(), *two.values()]
