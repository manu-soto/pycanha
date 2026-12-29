"""What a deck's blocks ask for that cannot be run, found before running them (own numbers)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import (
    Interpreter,
    OpsError,
    OpsUnsupportedError,
    ThermalModelView,
    default_library,
    ir,
    parse_block,
)
from pycanha.io.esatan.ops.ftypes import FType
from pycanha.io.esatan.ops.library import Routine
from pycanha.io.esatan.ops.preflight import changed_names, check
from pycanha.io.esatan.ops.storage import FArray
from pycanha.io.esatan.ops.subroutines import define, parse_subroutines

from .blocks import fixed_form

if TYPE_CHECKING:
    from pycanha.io.esatan.ops.ftypes import Value


def _view(**control: Value) -> ThermalModelView:
    """Nodes 1 and 2 joined by GL and GR, a constant and an array; 7 is an inactive node."""
    tm = ThermalModel("preflight")
    for number in (1, 2):
        node = pcc.tmm.Node(number)
        node.T = 290.0
        node.C = 10.0
        tm.tmm.add_node(node)
    tm.tmm.add_conductive_coupling(1, 2, 0.5)
    tm.tmm.add_radiative_coupling(1, 2, 0.1)
    table = FArray("TAB", FType.DOUBLE, [(1, 2), (1, 2)])
    values = FArray("VAL", FType.DOUBLE, [(1, 2)])
    for i, value in enumerate((0.0, 100.0, 1.0, 5.0)):
        table.store(i, value)
    return ThermalModelView(
        tm, arrays={"TAB": table, "VAL": values}, control=dict(control), inactive=(7,)
    )


def _check(
    *lines: str, routines: str = "", mismatch: str = "refuse", **control: Value
) -> list[OpsError]:
    view = _view(**control)
    library = default_library()
    library.register(Routine("SLCRNC", (), lambda _context, _args: None))  # as OpsRun does
    interpreter = Interpreter(
        view,
        library=library,
        diagnostics=DiagnosticCollector(),
        argument_mismatch=mismatch,  # type: ignore[arg-type]
    )
    parsed = parse_subroutines(routines) if routines else []
    define(interpreter, parsed)
    block = parse_block(fixed_form(*lines), name="$VARIABLES1", source="$VARIABLES1")
    return check(interpreter, view, [block], parsed)


def _constructs(errors: list[OpsError]) -> list[str]:
    assert all(isinstance(error, OpsUnsupportedError) for error in errors)
    return [error.construct for error in errors if isinstance(error, OpsUnsupportedError)]


def test_a_block_that_can_be_run_has_nothing_to_say() -> None:
    lines = (
        "DOUBLE PRECISION LOC, HERE(3)",
        "LOC = SIN(T1) + VAL(2) + GL(1, 2)",
        "DO 10 I = 1, 2",
        "HERE(I) = GR(1, 2, 1) + GL(I, 2)",
        "10| CONTINUE",
        "IF (LOC .GT. 0.0D0) THEN",
        "QI1 = INTRP1(LOC, TAB, 1) * T1(1)",
        "END IF",
        "CALL STATST('N2', 'B')",
    )
    assert _check(*lines) == []


def test_every_problem_is_found_with_its_line_whether_or_not_it_would_be_reached() -> None:
    errors = _check(
        "IF (.FALSE.) THEN",
        "GV(1, 2) = 1.0D0",
        "ELSE",
        "CALL SLGRDJ",
        "END IF",
        "X = QAI1",
        "CALL FLUXF('N1', T1)",
    )
    assert [error.line for error in errors] == [2, 4, 6, 7]
    assert all(error.source == "$VARIABLES1" for error in errors)
    assert _constructs(errors[:3]) == ["GV conductor", "SLGRDJ", "node entity QAI"]


@pytest.mark.parametrize(
    ("line", "code"),
    [
        ("QI9 = 1.0D0", "OPS_UNKNOWN_NODE"),
        ("GL(1, 9) = 1.0D0", "OPS_UNKNOWN_CONDUCTOR"),
        ("CALL NOTHERE(1)", "OPS_UNKNOWN_ROUTINE"),
        ("QI1 = NOTHERE(1)", "OPS_UNKNOWN_NAME"),
        ("CALL STATST('N2')", "OPS_CALL"),
        ("QI1 = INTRP1(20.0, TAB, 1)", "OPS_UNSUPPORTED_ARGUMENT"),
        ("QI1 = INTRP1(-20, TAB, 1)", "OPS_UNSUPPORTED_ARGUMENT"),
        ("QI1 = VAL(3)", "OPS_ARRAY_BOUNDS"),
        ("TAB(3, 1) = 1.0D0", "OPS_ARRAY_BOUNDS"),
        ("QI1 = VAL + 1.0D0", "OPS_TYPE"),
    ],
)
def test_a_mistake_that_shows_in_the_text(line: str, code: str) -> None:
    errors = _check(line)
    assert [error.code for error in errors] == [code]


def test_a_zero_is_no_mismatch_and_converting_accepts_the_others() -> None:
    assert _check("QI1 = INTRP1(0.0, TAB, 1) + INTRP1(-0, TAB, 1)") == []
    assert _check("QI1 = INTRP1(20.0, TAB, 1)", mismatch="convert") == []


def test_an_inactive_node_is_told_from_one_that_does_not_exist() -> None:
    assert _constructs(_check("QI7 = 1.0D0", "X = GL(1, 7)")) == [
        "entity of an inactive node",
        "conductor of an inactive node",
    ]


def test_what_depends_on_values_is_left_to_the_run() -> None:
    assert _check("N = 9", "QI1 = GL(1, N) + T1(N)", "VAL(N) = 0.0D0") == []


def test_only_the_routines_a_block_can_reach_are_checked() -> None:
    routines = fixed_form(
        "SUBROUTINE OUTER(A)",
        "CALL INNER",
        "A = QI1",
        "END",
        "SUBROUTINE INNER",
        "CALL SOLCYC",
        "END",
        "SUBROUTINE UNUSED",
        "CALL SLGEAR",
        "END",
    )
    assert _constructs(_check("CALL OUTER(X)", routines=routines)) == ["SOLCYC"]
    assert _check("QI1 = 1.0D0", routines=routines) == []


def test_a_routine_in_fortran_is_named() -> None:
    routines = "      SUBROUTINE FTN LANG = FORTRAN\n      X = 1\n      END\n"
    assert _constructs(_check("CALL FTN", routines=routines)) == ["LANG = FORTRAN routine"]


def test_the_control_constants_of_the_transient_solution() -> None:
    """Those SLCRNC refuses, only when it is called and no block sets them."""
    times: Any = {"TIMEND": 60.0, "DTIMEI": 10.0, "OUTINT": 20.0}
    assert _check("QI1 = 1.0D0", DTMAX=5.0, METHOD=1) == []
    assert _check("CALL SLCRNC", **times) == []
    assert len(_check("CALL SLCRNC", METHOD=1, **times)) == 1
    assert _check("METHOD = 2", "CALL SLCRNC", METHOD=1, **times) == []
    assert _check("METHOD = 1") == []
    (error,) = _check("METHOD = 1", "CALL SLCRNC", **times)
    assert error.line == 1


@pytest.mark.parametrize(
    ("control", "code"),
    [
        ({"TIMEND": None}, "OPS_CONTROL"),
        ({"OUTINT": 0.0}, "OPS_CONTROL"),
        ({"DTMAX": 5.0}, "OPS_UNSUPPORTED"),
        ({"DAMPT": 3.0}, "OPS_UNSUPPORTED"),
    ],
)
def test_times_slcrnc_cannot_run_with(control: dict[str, Any], code: str) -> None:
    given = {"TIMEND": 60.0, "DTIMEI": 10.0, "OUTINT": 20.0, **control}
    times: Any = {name: value for name, value in given.items() if value is not None}
    (error,) = _check("CALL SLCRNC", **times)
    assert error.code == code
    # Left to the run when a block sets it, or a routine may through its argument.
    (name,) = control
    assert _check(f"{name} = T1", "CALL SLCRNC", **times) == []
    routines = fixed_form("SUBROUTINE GIVE(X)", "DOUBLE PRECISION X", "X = 1.0D0", "END")
    assert _check(f"CALL GIVE({name})", "CALL SLCRNC", routines=routines, **times) == []


@pytest.mark.parametrize(
    ("lines", "construct"),
    [
        (("DO 10 X = 1, 2", "10| CONTINUE"), "DO variable that is not a local INTEGER"),
        (("DO 10 NLOOP = 1, 2", "10| CONTINUE"), "DO variable that is not a local INTEGER"),
        (("DO 10 I = 1.0, 2.0", "10| CONTINUE"), "DO loop with non-INTEGER bounds"),
        (("REAL X", "INTEGER X"), "a name declared twice"),
        (("CALL VARIABLES1",), "CALL of the VARIABLES1 block"),
    ],
)
def test_what_the_interpreter_would_refuse_later(lines: tuple[str, ...], construct: str) -> None:
    assert _constructs(_check(*lines)) == [construct]


def test_a_function_whose_type_is_declared_is_a_call() -> None:
    routines = fixed_form("DOUBLE PRECISION FUNCTION HEAT(X)", "HEAT = QAI1 + X", "END")
    lines = ("DOUBLE PRECISION HEAT", "QI1 = HEAT(1.0D0)")
    assert _constructs(_check(*lines, routines=routines)) == ["node entity QAI"]
    assert _check("DOUBLE PRECISION HEAT(2)", "QI1 = HEAT(1)", routines=routines) == []


def test_the_names_a_block_changes_are_found_in_a_few_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deck has tens of thousands of assignments: one pass over the block for each is too many."""
    lines = ("DOUBLE PRECISION OWN", "OWN = 1.0D0", *["CONST = OWN"] * 200)
    block = parse_block(fixed_form(*lines), name="$VARIABLES1")
    passes = []
    statements = ir.Block.statements

    def counted(body: ir.Block) -> Any:
        passes.append(body)
        return statements(body)

    monkeypatch.setattr(ir.Block, "statements", counted)
    found = changed_names([block], (), default_library())
    assert [name for _, _, name in found] == ["CONST"] * 200
    assert len(passes) < 5


def test_a_refused_statement_is_found() -> None:
    block = parse_block(fixed_form("READ(5, *) X"), name="$INITIAL")
    refused = [s for s in block.statements() if isinstance(s, ir.Refused)]
    assert _constructs(_check("READ(5, *) X")) == [s.construct for s in refused]
    assert refused
