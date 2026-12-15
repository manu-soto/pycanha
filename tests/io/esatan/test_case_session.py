"""The session a model's files share: values with kinds and shapes, and the geometry's symbols."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha.gmm import GeometryModel
from pycanha.io.esatan.cases import ValueStore, WorkbenchSession, read_erg_session
from pycanha.io.esatan.lang import ast, evaluate, parse
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.lang.evaluate import EvaluationError, Value
from pycanha.io.esatan.lang.signatures import (
    ArgType,
    Matrix,
    Param,
    Reference,
    Signature,
    bind,
)

if TYPE_CHECKING:
    from pathlib import Path


# -- values --------------------------------------------------------------------


def test_a_real_refuses_an_integer_and_an_integer_a_fraction() -> None:
    store = ValueStore()
    store.declare("REAL", "r")
    store.declare("INTEGER", "n")
    assert "INTEGER" in store.assign("r", 3)
    assert store.is_unassigned("r")
    assert store.assign("r", 3.0) == ""
    assert "REAL" in store.assign("n", 2.5)
    assert store.assign("n", 2) == ""
    assert store.variables == {"r": 3.0, "n": 2}


def test_a_scalar_declared_without_a_value_has_none() -> None:
    store = ValueStore()
    store.declare("REAL", "a")
    store.declare("REAL", "c", (), 2.0)
    assert store.is_unassigned("a")
    assert not store.is_unassigned("c")
    assert "a" not in store.variables


def test_a_const_keeps_its_value() -> None:
    store = ValueStore()
    store.declare("REAL", "k", (), 1.0, const=True)
    assert "CONST" in store.assign("k", 2.0)
    assert store.variables["k"] == 1.0


def test_a_vector_starts_at_zeros_and_takes_elements_from_one() -> None:
    store = ValueStore()
    store.declare("REAL", "v", (3,))
    store.declare("INTEGER", "flags", (2,))
    assert store.variables["v"] == (0.0, 0.0, 0.0)
    assert store.variables["flags"] == (0, 0)
    assert store.assign_element("v", (2,), 5.0) == ""
    assert store.assign_element("v", (3,), 1) == ""
    assert store.variables["v"] == (0.0, 5.0, 1.0)
    assert "no element [4]" in store.assign_element("v", (4,), 1.0)
    assert "indexed with 2" in store.assign_element("v", (1, 1), 1.0)


def test_a_matrix_keeps_its_shape_and_fills_row_by_row() -> None:
    store = ValueStore()
    store.declare("REAL", "m", (3, 7))
    assert store.matrix("m") == Matrix.zeros((3, 7))
    store.declare("REAL", "t", (2, 2), (0.0, 1.0, 10.0, 2.0))
    table = store.matrix("t")
    assert table is not None
    assert table.rows() == ((0.0, 1.0), (10.0, 2.0))
    assert store.assign_element("t", (2, 1), 20.0) == ""
    assert store.variables["t"] == (0.0, 1.0, 20.0, 2.0)
    assert "cannot take" in store.declare("REAL", "bad", (2, 2), (1.0, 2.0, 3.0))


def test_a_point_holds_three_numbers() -> None:
    store = ValueStore()
    store.declare("POINT", "p", (), (0.0, 0.0, 1.0))
    assert "holds 3 numbers" in store.assign("p", 1.0)
    store.declare("POINT", "corners", (2,))
    assert store.variables["corners"] == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def test_a_deleted_value_is_gone() -> None:
    store = ValueStore()
    store.declare("INTEGER", "n", (), 1)
    assert store.delete("n")
    assert "n" not in store
    assert not store.delete("n")


# -- the geometry's symbols ---------------------------------------------------------


_GEOMETRY = """BEGIN_MODEL TWIN WORKBENCH_V1
INTEGER rows = 3;
REAL tab[rows, 2] = {0.0, 1.0, 100.0, 2.0, 200.0, 4.0};
REAL v[2] = {1.0, 2.0};
REAL later;
INTEGER n = 4;
POINT up = [0.0, 0.0, 1.0];
GEOMETRY P;
P = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase = 1);
GROUP g = {"P"};
GEOMETRY TWIN;
TWIN = P;
END_MODEL
"""


def read(tmp_path: Path) -> WorkbenchSession:
    path = tmp_path / "twin.erg"
    path.write_text(_GEOMETRY, encoding="utf-8")
    session, _ = read_erg_session(path, on_diagnostic=lambda _: None)
    return session


def test_the_session_keeps_what_the_geometry_declared(tmp_path: Path) -> None:
    session = read(tmp_path)
    assert session.model_name == "TWIN"
    assert session.markers == ("WORKBENCH_V1",)
    assert isinstance(session.geometry, GeometryModel)
    assert session.geometry.name == "TWIN"
    assert session.kind_of("P") == "GEOMETRY"
    assert session.kind_of("g") == "GROUP"
    assert session.values.variables["n"] == 4
    assert session.values.shapes["tab"] == (3, 2)
    assert session.values.variables["up"] == (0.0, 0.0, 1.0)
    assert session.values.shapes["v"] == (2,)
    assert session.values.is_unassigned("later")
    assert session.deferred is not None
    assert [group.name for group in session.deferred.groups] == ["g"]
    assert session.files == [str(tmp_path / "twin.erg")]


def test_the_geometry_is_read_as_read_erg_into_reads_it(tmp_path: Path) -> None:
    session = read(tmp_path)
    assert isinstance(session.geometry, GeometryModel)
    assert session.geometry.get_item("P") is not None


class SessionScope:
    """What a case file sees: the session's values and symbols."""

    def __init__(self, session: WorkbenchSession) -> None:
        self.session = session

    def value(self, expr: ast.Expr, line: int) -> Value | None:
        try:
            return evaluate(expr, self.session.values.variables)
        except EvaluationError:
            return None

    def kind_of(self, name: str) -> str | None:
        return self.session.kind_of(name)

    def matrix(self, name: str) -> Matrix | None:
        return self.session.values.matrix(name)


def test_a_case_file_sees_a_matrix_of_the_geometry_with_its_shape(tmp_path: Path) -> None:
    session = read(tmp_path)
    table = session.values.matrix("tab")
    assert table is not None
    assert table.shape == (3, 2)
    assert table.rows()[1] == (100.0, 2.0)
    signature = Signature(
        "USE",
        (
            Param(name="data", type=ArgType.MATRIX, columns=2),
            Param(name="axis", type=ArgType.VECTOR),
            Param(name="where", type=ArgType.SYMBOL, kinds=("GEOMETRY",)),
        ),
    )
    (call,) = parse(
        "BEGIN_MODEL TWIN\nUSE(data = tab, axis = up, where = P);\nEND_MODEL\n"
    ).statements
    assert isinstance(call, ast.CallStmt)
    diagnostics = DiagnosticCollector(on_diagnostic=lambda _: None)
    binding = bind(signature, call, SessionScope(session), diagnostics, prefix="ERK")
    assert not diagnostics.items
    assert binding.get("data") == table
    assert binding.get("axis") == (0.0, 0.0, 1.0)
    assert binding.get("where") == Reference("GEOMETRY", "P")


def test_read_erg_into_is_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "twin.erg"
    path.write_text(_GEOMETRY, encoding="utf-8")
    model = GeometryModel("TWIN")
    diagnostics = model.io.read_esatan_erg(path, on_diagnostic=lambda _: None)
    assert model.get_item("P") is not None
    assert "ERG_MODEL_NAME" not in diagnostics.codes()


@pytest.mark.parametrize(("kind", "value"), [("LOGICAL", 1), ("STRING", 2.0)])
def test_a_logical_and_a_string_hold_their_own_kind(kind: str, value: Value) -> None:
    store = ValueStore()
    store.declare(kind, "x")
    assert store.assign("x", value) != ""
