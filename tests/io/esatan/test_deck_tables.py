"""``$TABLE`` arrays of a ``.d`` file."""

from __future__ import annotations

import pytest

import pycanha as pc
from pycanha.io.esatan import arrays
from pycanha.io.esatan_reader import ESATANReader


def test_one_variable() -> None:
    table = arrays.parse_table("TQ(X)\n 0.0, 10.0,\n 5.0, 20.0,\n 9.0, 25.0")
    assert isinstance(table, arrays.DeckTable)
    assert table.variables == ("X",)
    assert table.points.tolist() == [[0.0, 10.0], [5.0, 20.0], [9.0, 25.0]]


def test_two_variables_with_a_new_list() -> None:
    table = arrays.parse_table(
        "HT(U, W)\n U = 1.0, 2.0, 3.0,\n W = 10.0, 0.1, 0.2, 0.3,\n"
        " W = 20.0, 0.4, 0.5, 0.6,\n U = 5.0, 6.0,\n W = 30.0, 0.7, 0.8"
    )
    assert isinstance(table, arrays.DeckTable)
    assert table.variables == ("U", "W")
    assert table.points.tolist() == [
        [1.0, 10.0, 0.1],
        [2.0, 10.0, 0.2],
        [3.0, 10.0, 0.3],
        [1.0, 20.0, 0.4],
        [2.0, 20.0, 0.5],
        [3.0, 20.0, 0.6],
        [5.0, 30.0, 0.7],
        [6.0, 30.0, 0.8],
    ]


def test_the_list_may_be_of_the_second_variable() -> None:
    table = arrays.parse_table("HT(U, W)\n W = 10.0, 20.0,\n U = 1.0, 0.1, 0.2")
    assert isinstance(table, arrays.DeckTable)
    assert table.points.tolist() == [[1.0, 10.0, 0.1], [1.0, 20.0, 0.2]]


def test_deferred_table() -> None:
    assert arrays.parse_table("DT(X, Y) /DEFERRED/") == "DT"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("T3(X, Y, Z)\n X = 1.0, Y = 2.0, 0.0, 1.0", "3 independent variables"),
        ("T1(X)\n 1.0, 2.0, 3.0", "x, v pairs"),
        ("T2(X, Y)\n Z = 1.0, 2.0", "Z is not one of its variables"),
        ("T2(X, Y)\n 1.0, X = 2.0", "values before the first variable"),
        # A short row is not a new list.
        ("T2(X, Y)\n X = 1.0, 2.0, 3.0,\n Y = 5.0, 0.1, 0.2", "has 2 values for a list of 3"),
    ],
)
def test_unreadable_tables(text: str, message: str) -> None:
    with pytest.raises(arrays.ArrayDefinitionError, match=message):
        arrays.parse_table(text)


def test_the_reader_keeps_tables_and_reports_what_it_cannot_read() -> None:
    reader = ESATANReader(pc.tmm.ThermalMathematicalModel("tables"))
    reader.parse_arrays(
        "$REAL\nKV(2) = 1.0, 2.0;\n$TABLE\nTQ(X)\n0.0, 1.0,\n1.0, 2.0;\n"
        "DT(X) /DEFERRED/;\nT3(X, Y, Z)\nX = 1.0, Y = 1.0, 0.0, 5.0;\n"
    )
    assert set(reader.tables) == {"TQ"}
    assert reader.tables["TQ"].points.tolist() == [[0.0, 1.0], [1.0, 2.0]]
    assert set(reader.arrays) == {"KV"}
    assert reader.diagnostics.counts() == {"DECK_ARRAY_DEFERRED": 1, "DECK_ARRAY_NOT_READ": 1}
