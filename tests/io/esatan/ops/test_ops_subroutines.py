"""The model's own routines from a $SUBROUTINES block (own numbers)."""

from __future__ import annotations

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import (
    Interpreter,
    OpsSyntaxError,
    OpsUnsupportedError,
    ThermalModelView,
    default_library,
    parse_block,
)
from pycanha.io.esatan.ops.ftypes import FType, Value
from pycanha.io.esatan.ops.storage import FArray
from pycanha.io.esatan.ops.subroutines import define, parse_subroutines

from .blocks import fixed_form

# The shape of the routines a generated orbit deck carries.
GENERATED = fixed_form(
    "SUBROUTINE QCYCLC LANG = MORTRAN",
    "QS1 = INTCYC(TIMEM, ORBTIM, SU1, 1, PERIOD, 0.0D0)",
    "QS2 = 0.000000",
    "RETURN",
    "END",
    "SUBROUTINE QAVERG LANG = MORTRAN",
    "QS1 = 531.591019",
    "QS2 = 0.000000",
    "RETURN",
    "END",
)
VARIABLES1 = fixed_form(
    "IF (SOLVER(:2) .EQ. 'SS') THEN",
    "    CALL QAVERG",
    "ELSE",
    "    CALL QCYCLC",
    "END IF",
)


def _model(control: dict[str, Value]) -> tuple[ThermalModel, Interpreter]:
    tm = ThermalModel("orbit")
    for number in (1, 2):
        tm.tmm.add_node(pcc.tmm.Node(number))
    tm.tmm.parameters.add_parameter("PERIOD", 6000.0)
    arrays = {
        "ORBTIM": FArray("ORBTIM", FType.DOUBLE, [(1, 3)], [0.0, 3000.0, 6000.0]),
        "SU1": FArray("SU1", FType.DOUBLE, [(1, 3)], [100.0, 400.0, 100.0]),
    }
    view = ThermalModelView(tm, arrays=arrays, control=control)
    interpreter = Interpreter(
        view, library=default_library(), diagnostics=DiagnosticCollector(strict=True)
    )
    define(interpreter, parse_subroutines(GENERATED))
    return tm, interpreter


def test_the_generated_cyclic_and_mean_fluxes() -> None:
    control: dict[str, Value] = {"SOLVER": "SLCRNC", "TIMEM": 1500.0}
    tm, interpreter = _model(control)
    block = parse_block(VARIABLES1)
    interpreter.run(block)
    assert tm.tmm.nodes.get_qs(1) == 250.0
    control["SOLVER"] = "SSLU"
    interpreter.run(block)
    # A REAL literal: the single-precision value reaches the model.
    assert tm.tmm.nodes.get_qs(1) == float(np.float32(531.591019))
    assert tm.tmm.nodes.get_qs(1) != 531.591019


def test_a_function_and_arguments_by_reference() -> None:
    tm, interpreter = _model({})
    routines = fixed_form(
        "DOUBLE PRECISION FUNCTION AVG2(A, B)",
        "DOUBLE PRECISION A, B",
        "AVG2 = (A + B) / 2.0D0",
        "RETURN",
        "END",
        "SUBROUTINE TWICE(N, V)",
        "V = N * 2.0D0",
        "END",
    )
    define(interpreter, parse_subroutines(routines))
    interpreter.run(parse_block(fixed_form("QI1 = AVG2(1.0D0, 2.0D0)", "CALL TWICE(3, QI2)")))
    assert (tm.tmm.nodes.get_qi(1), tm.tmm.nodes.get_qi(2)) == (1.5, 6.0)
    with pytest.raises(OpsUnsupportedError) as caught:
        interpreter.run(parse_block(fixed_form("QI1 = AVG2(1.0, 2.0D0)")))
    assert caught.value.construct == "REAL argument for a DOUBLE PRECISION parameter"


@pytest.mark.parametrize(
    ("head", "declared", "value"),
    [
        ("CHARACTER*4 FUNCTION NVAL(P)", "DOUBLE PRECISION P", "ABCD"),
        ("FUNCTION NVAL(P)", "CHARACTER*4 NVAL", "ABCD"),
        ("FUNCTION NVAL(P)", "CHARACTER NVAL*4", "ABCD"),
        ("CHARACTER FUNCTION NVAL(P)", "DOUBLE PRECISION P", "A"),
    ],
)
def test_a_string_function_returns_its_length(head: str, declared: str, value: str) -> None:
    tm, interpreter = _model({})
    body = ("NVAL = 'ABCDEFG'", "RETURN", "END")
    define(interpreter, parse_subroutines(fixed_form(head, declared, *body)))
    interpreter.run(parse_block(fixed_form(f"IF (NVAL(1.0D0) .EQ. '{value}') QI1 = 7.0D0")))
    assert tm.tmm.nodes.get_qi(1) == 7.0


@pytest.mark.parametrize("declared", ["CHARACTER*3 C", "CHARACTER C*3"])
def test_a_text_argument_has_the_length_the_routine_declares(declared: str) -> None:
    tm, interpreter = _model({})
    routine = ("SUBROUTINE CODE(C, N)", declared, "INTEGER N", "N = 0")
    body = ("IF (C .EQ. 'ABC') N = 1", "C = 'xyzw'", "RETURN", "END")
    define(interpreter, parse_subroutines(fixed_form(*routine, *body)))
    calls = ("CHARACTER*8 LONG", "CHARACTER*2 TINY", "INTEGER N", "LONG = 'ABCDEFGH'")
    checks = (
        "CALL CODE(LONG, N)",
        "IF (N .EQ. 1 .AND. LONG .EQ. 'xyzDEFGH') QI1 = 7.0D0",
        # One shorter than declared stays as it is.
        "TINY = 'AB'",
        "CALL CODE(TINY, N)",
        "IF (N .EQ. 0 .AND. TINY .EQ. 'xy') QI2 = 7.0D0",
    )
    interpreter.run(parse_block(fixed_form(*calls, *checks)))
    assert (tm.tmm.nodes.get_qi(1), tm.tmm.nodes.get_qi(2)) == (7.0, 7.0)


@pytest.mark.parametrize(
    ("head", "declared", "value"),
    [
        ("DOUBLE PRECISION FUNCTION NVAL(P)", "P", 2.6),
        ("FUNCTION NVAL(P)", "NVAL, P", 2.6),
        # N to be an INTEGER, as nothing says otherwise.
        ("FUNCTION NVAL(P)", "P", 2.0),
    ],
    ids=["in its head", "in its body", "nowhere"],
)
def test_the_type_of_a_function_may_be_declared_in_its_body(
    head: str, declared: str, value: float
) -> None:
    tm, interpreter = _model({})
    routine = fixed_form(head, f"DOUBLE PRECISION {declared}", "NVAL = 2.0D0 * P", "RETURN", "END")
    define(interpreter, parse_subroutines(routine))
    interpreter.run(parse_block(fixed_form("QI1 = NVAL(1.3D0)")))
    assert tm.tmm.nodes.get_qi(1) == value


def test_a_fortran_routine_is_refused_by_name() -> None:
    _, interpreter = _model({})
    define(interpreter, parse_subroutines(fixed_form("SUBROUTINE UFIX LANG = FORTRAN", "END")))
    with pytest.raises(OpsUnsupportedError) as caught:
        interpreter.run(parse_block(fixed_form("CALL UFIX")))
    assert caught.value.construct == "LANG = FORTRAN routine"


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (("X = 1", "END"), "expected SUBROUTINE"),
        (("SUBROUTINE NOEND", "X = 1"), "has no END"),
    ],
)
def test_subroutine_block_errors(lines: tuple[str, ...], message: str) -> None:
    with pytest.raises(OpsSyntaxError, match=message):
        parse_subroutines(fixed_form(*lines))
