"""Running operations blocks: typing, names, simple statements."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.ops import OpsRuntimeError, OpsUnsupportedError, parse_block
from pycanha.io.esatan.ops.interpreter import Interpreter, OpsStop

from .blocks import Constants
from .blocks import run_block as _run

# -- Fortran 77 typing ---------------------------------------------------------


def test_assignments_follow_fortran_typing() -> None:
    m = Constants(R=1.0, S=1.0, K=0, Q=1.0)
    _run(m, "R = 1/2*10.0", "S = 0.1", "K = 7.9", "Q = 0.32 * 1.1")
    assert m["R"] == 0.0
    assert m["S"] == 0.10000000149011612
    assert m["K"] == 7
    # The single-precision product of two REAL literals, not 0.35200000000000004.
    assert m["Q"] == 0.35199999809265137


def test_undeclared_names_take_the_implicit_type_with_a_warning() -> None:
    m = Constants(X=0.0, Y=0.0)
    interpreter = _run(m, "N = 7 / 2", "X = N", "A = 7 / 2.0D0", "Y = A")
    assert (m["X"], m["Y"]) == (3.0, 3.5)
    assert "OPS_IMPLICIT_TYPE" in interpreter.diagnostics.codes()


def test_declarations_and_parameters() -> None:
    m = Constants(X=0.0, MODE="Hot  ")
    _run(
        m,
        "INTEGER IA(3)",
        "CHARACTER*4 S",
        "PARAMETER (H = 0.5D0, N = 2)",
        "S = 'Nominal'",
        "MODE = S(1:3)",
        "IA(1) = 1",
        "IA(N) = 4",
        "IA(N + 1) = 9",
        "X = (IA(1) + IA(2) + IA(3)) * H",
    )
    assert m["X"] == 7.0
    assert m["MODE"] == "Nom  "


def test_locals_do_not_keep_values_between_runs() -> None:
    m = Constants(X=0.0)
    block = parse_block("      N = N + 1\n      X = N\n")
    with pytest.raises(OpsRuntimeError) as caught:
        Interpreter(m).run(block)
    assert caught.value.code == "OPS_UNDEFINED"
    assert caught.value.line == 1


def test_and_stops_at_a_deciding_first_operand() -> None:
    m = Constants(B=True)
    _run(m, "INTEGER IA(2), K", "K = 0", "B = K .GT. 0 .AND. IA(K) .GT. 0")
    assert m["B"] is False
    with pytest.raises(OpsRuntimeError) as caught:
        _run(m, "INTEGER IA(2), K", "K = 0", "B = K .EQ. 0 .AND. IA(K) .GT. 0")
    assert caught.value.code == "OPS_ARRAY_BOUNDS"


# -- simple statements ---------------------------------------------------------


def test_return_and_stop() -> None:
    m = Constants(X=0.0)
    _run(m, "X = 1", "RETURN", "X = 2")
    assert m["X"] == 1.0
    with pytest.raises(OpsStop) as caught:
        _run(m, "STOP 'done'")
    assert caught.value.code == "done"


def test_refused_statements() -> None:
    m = Constants(X=0.0)
    with pytest.raises(OpsUnsupportedError) as caught:
        _run(m, "X = 2", "READ(5, *) X")
    assert (caught.value.construct, caught.value.line) == ("READ", 2)
    with pytest.raises(OpsUnsupportedError) as caught:
        _run(m, "X = 3", "SAVE")
    assert caught.value.construct == "SAVE"
    assert m["X"] == 2.0  # a block holding a specification it refuses does not start


def test_output_is_skipped_with_a_warning() -> None:
    interpreter = _run(Constants(), "PRINT *, 'Orbit'", "WRITE(6, *) 1")
    assert interpreter.diagnostics.codes() == {"OPS_OUTPUT_SKIPPED"}


def test_genmor_runs_the_attached_code() -> None:
    calls: list[str] = []
    _run(Constants(), "GENMOR", genmor=lambda: calls.append("data"))
    assert calls == ["data"]
    with pytest.raises(OpsUnsupportedError):
        _run(Constants(), "GENMOR")


@pytest.mark.parametrize(
    ("statement", "code"),
    [
        ("CALL USOLVE", "OPS_UNKNOWN_ROUTINE"),
        ("X = NOSUCH(1)", "OPS_UNKNOWN_NAME"),
        ("X = MAX(1, 2.0)", "OPS_INTRINSIC"),
        ("X = Y", "OPS_UNDEFINED"),
        ("X = .TRUE.", "OPS_TYPE"),
        ("X(1) = 2", "OPS_UNKNOWN_NAME"),
    ],
)
def test_runtime_errors(statement: str, code: str) -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        _run(Constants(X=0.0), statement)
    assert caught.value.code == code


def test_a_parameter_cannot_be_assigned() -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        _run(Constants(), "PARAMETER (I = 1)", "I = 3")
    assert (caught.value.code, caught.value.line) == ("OPS_READ_ONLY", 2)


def test_control_flow_is_refused_until_it_is_run() -> None:
    with pytest.raises(OpsUnsupportedError) as caught:
        _run(Constants(X=0.0), "IF (.TRUE.) X = 1")
    assert caught.value.construct == "IfBlock statement"
