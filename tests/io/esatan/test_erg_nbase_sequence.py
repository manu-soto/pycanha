"""The first number that a statement gives to several shells is that of one sequence.

"If the same number is used, then a single sequence is used", also "across
repeated calls", say the attributes of ``SET_ATTRIBUTE_RECURSIVE`` and
``DEFINE_GEOMETRY_ATTRIBUTES``.  Each shell started from the number instead, and
those of different shells were the same nodes.  The cases are what ESATAN-TMS
2026 numbered when asked.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from pycanha.gmm import GeometryItem, GeometryModel

if TYPE_CHECKING:
    from pathlib import Path


def _plate(name: str, cells: int, first: int) -> str:
    return (
        f"GEOMETRY {name};\n{name} = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, "
        f"nodes1 = {cells}, nbase1 = {first}, nbase2 = {first + 5000});\n"
    )


def _box(name: str, first: int) -> str:
    return (
        f"GEOMETRY {name};\n{name} = SHELL_SCS_BOX(xmax = 1.0, ymax = 1.0, height = 1.0, "
        f"nbase1 = {first}, nbase2 = {first + 5000});\n"
    )


def _numbers(tmp_path: Path, body: str, side: int = 1) -> dict[str, list[int]]:
    """The node numbers of each shell, the faces of a box one after another."""
    path = tmp_path / "model.erg"
    path.write_text(f"BEGIN_MODEL M\n{body}M = G;\nEND_MODEL\n", encoding="utf-8")
    model = GeometryModel("M")
    model.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)
    numbers: dict[str, list[int]] = {}
    for item in model.children_recursive():
        if isinstance(item, GeometryItem):
            mesh = item.thermal_mesh
            cells = numbers.setdefault(re.sub(r"_face\d+$", "", item.name), [])
            cells.extend(
                mesh.node_of(i, j, side)
                for j in range(len(mesh.dir2_mesh) - 1)
                for i in range(len(mesh.dir1_mesh) - 1)
            )
    return numbers


_TWO = _plate("P", 2, 10) + _plate("Q", 3, 100)
_GROUP = _TWO + "GEOMETRY G;\nG = P + Q;\n"
_SET = "SET_ATTRIBUTE_RECURSIVE(geometry = "
_DEFINE = "DEFINE_GEOMETRY_ATTRIBUTES(geometry = "
_ON = [1000, 1001], [1002, 1003, 1004]


@pytest.mark.parametrize(
    ("statements", "p", "q"),
    [
        (_SET + "G, nbase1 = 1000);", *_ON),
        (_DEFINE + "G, shell_surfaces = {1}, nbase = 1000);", *_ON),
        # Across repeated statements, of either kind.
        (_SET + "P, nbase1 = 1000);" + _SET + "Q, nbase1 = 1000);", *_ON),
        (_SET + "Q, nbase1 = 1000);" + _SET + "P, nbase1 = 1000);", *_ON),
        (_SET + "P, nbase1 = 1000);" + _DEFINE + "Q, shell_surfaces = {1}, nbase = 1000);", *_ON),
        (_SET + "G, nbase1 = 1000);" + _SET + "P, nbase1 = 1000);", *_ON),
        # The steps of each shell.
        (_SET + "G, nbase1 = 1000, ndelta1 = 5);", [1000, 1005], [1010, 1015, 1020]),
        (
            _SET + "P, nbase1 = 1000, ndelta1 = 10);" + _SET + "Q, nbase1 = 1000, ndelta1 = 3);",
            [1000, 1010],
            [1020, 1023, 1026],
        ),
        # An edit keeps the number the sequence gave; the next statement counts it.
        (_SET + "G, nbase1 = 1000); Q.NODES1 = 4;", [1000, 1001], [1002, 1003, 1004, 1005]),
        (
            _SET + "P, nbase1 = 1000); P.NODES1 = 4;" + _SET + "Q, nbase1 = 1000);",
            [1000, 1001, 1002, 1003],
            [1004, 1005, 1006],
        ),
        # A definition and an assignment to one shell start from the number itself.
        (_SET + "P, nbase1 = 1000); Q.NBASE1 = 1000;", [1000, 1001], [1000, 1001, 1002]),
        # Out of a sequence by being given to another.
        (
            _SET + "P, nbase1 = 1000);" + _SET + "P, nbase1 = 2000);" + _SET + "Q, nbase1 = 1000);",
            [2000, 2001],
            [1000, 1001, 1002],
        ),
        # But not by a number of its own, which the next statement on the sequence takes back.
        (_SET + "P, nbase1 = 1000); P.NBASE1 = 2000;" + _SET + "Q, nbase1 = 1000);", *_ON),
        # Two sub-models have one sequence, named before the number or after it.
        (
            _SET + 'P, model1 = "PA");' + _SET + 'Q, model1 = "PB");' + _SET + "G, nbase1 = 1000);",
            *_ON,
        ),
        (_SET + "G, nbase1 = 1000);" + _SET + 'P, model1 = "PA");', *_ON),
        # No number leaves the numbers as they are.
        (_SET + "G, nbase1 = 0);", [10, 11], [100, 101, 102]),
    ],
)
def test_a_number_given_to_several_shells(
    tmp_path: Path, statements: str, p: list[int], q: list[int]
) -> None:
    assert _numbers(tmp_path, _GROUP + statements + "\n") == {"P": p, "Q": q}


def test_the_two_surfaces_of_a_shell_share_the_number(tmp_path: Path) -> None:
    body = _GROUP + _SET + "G, nbase1 = 1000, nbase2 = 1000);\n"
    expected = {"P": _ON[0], "Q": _ON[1]}
    assert _numbers(tmp_path, body, side=1) == expected
    assert _numbers(tmp_path, body, side=2) == expected


@pytest.mark.parametrize("group", ["Z + A", "P2 + Z + P10"])
def test_the_shells_are_numbered_in_the_order_of_their_names(tmp_path: Path, group: str) -> None:
    body = _plate("Z", 1, 10) + _plate("P2", 1, 20) + _plate("P10", 2, 30)
    body += "GEOMETRY A;\nA = P2 + P10;\n" if "A" in group else ""
    body += f"GEOMETRY G;\nG = {group};\n" + _SET + "G, nbase1 = 1000);\n"
    assert _numbers(tmp_path, body) == {"P10": [1000, 1001], "P2": [1002], "Z": [1003]}


def test_a_box_takes_a_number_for_each_face(tmp_path: Path) -> None:
    body = _box("B", 10) + _plate("C", 2, 100) + "GEOMETRY G;\nG = C + B;\n"
    body += _SET + "G, nbase1 = 1000);\n"
    boxed = {"B": list(range(1000, 1006)), "C": [1006, 1007]}
    assert _numbers(tmp_path, body) == boxed
    renamed = 'RENAME(old_name = "B", new_name = "D");\n' + _SET + "C, nbase1 = 1000);\n"
    assert _numbers(tmp_path, body + renamed) == {
        "C": [1000, 1001],
        "B": list(range(1002, 1008)),
    }


def test_a_cutter_takes_no_number(tmp_path: Path) -> None:
    body = _box("A", 4000) + _plate("B", 3, 10) + _plate("C", 2, 100)
    body += "GEOMETRY D;\nD = B - A;\nGEOMETRY G;\nG = D + C;\n" + _SET + "G, nbase1 = 1000);\n"
    numbers = _numbers(tmp_path, body)
    assert numbers["B"] == [1000, 1001, 1002]
    assert numbers["C"] == [1003, 1004]
