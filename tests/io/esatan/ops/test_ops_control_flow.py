"""Running the control flow of operations blocks."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.ops import OpsRuntimeError, OpsSyntaxError, OpsUnsupportedError

from .blocks import Constants
from .blocks import run_block as _run


def test_block_if_takes_the_first_true_branch() -> None:
    m = Constants(T=15.0, Q=0.0)
    _run(
        m,
        "IF (T .GT. 20.0) THEN",
        "Q = 1",
        "ELSE IF (T .GT. 10.0) THEN",
        "Q = 2",
        "ELSE IF (T .GT. 0.0) THEN",
        "Q = 3",
        "ELSE",
        "Q = 4",
        "END IF",
    )
    assert m["Q"] == 2.0


def test_a_statement_not_reached_has_no_effect_even_if_refused() -> None:
    m = Constants(X=0.0)
    _run(m, "IF (.FALSE.) READ(5, *) X", "X = 1")
    assert m["X"] == 1.0


def test_do_loops_fix_their_count_on_entry() -> None:
    m = Constants(S=0.0, LAST=0)
    _run(m, "DO I = 10, 1, -3", "S = S + I", "END DO", "LAST = I")
    assert m["S"] == 10 + 7 + 4 + 1
    assert m["LAST"] == -2
    _run(m, "DO J = 5, 1", "S = -1", "END DO", "LAST = J")
    assert m["LAST"] == 5


def test_a_labelled_do_loop_fills_an_array() -> None:
    m = Constants(X=0.0)
    _run(
        m,
        "INTEGER IA(3), I",
        "DO 10 I = 1, 3",
        "IA(I) = I * I",
        "10|CONTINUE",
        "X = IA(1) + IA(2) + IA(3)",
    )
    assert m["X"] == 14.0


def test_while_repeat_and_their_pass_limit() -> None:
    m = Constants(N=0)
    _run(m, "WHILE (N .LT. 5)", "N = N + 2", "ENDWHILE")
    assert m["N"] == 6
    _run(m, "REPEAT", "N = N - 4", "UNTIL (N .LT. 0)")
    assert m["N"] == -2
    with pytest.raises(OpsRuntimeError) as caught:
        _run(m, "WHILE (N .LT. 0)", "ENDWHILE", loop_limit=10)
    assert caught.value.code == "OPS_LOOP_LIMIT"


def test_select_case() -> None:
    m = Constants(K=4, X=0.0)
    lines = ("SELECT CASE (K)", "CASE 1, 3:5", "X = 1", "CASE (6:)", "X = 2", "CASE ELSE")
    _run(m, *lines, "X = 3", "END SELECT")
    assert m["X"] == 1.0
    m.refs["K"].set(9)
    _run(m, *lines, "X = 3", "END SELECT")
    assert m["X"] == 2.0
    m.refs["K"].set(0)
    _run(m, *lines, "X = 3", "END SELECT")
    assert m["X"] == 3.0


def test_goto_backwards_and_out_of_a_loop() -> None:
    m = Constants(N=0, HIT=0)
    _run(
        m,
        "20|N = N + 1",
        "IF (N .LT. 3) GOTO 20",
        "DO I = 1, 100",
        "IF (I .EQ. 4) GO TO 30",
        "END DO",
        "30|HIT = I",
    )
    assert (m["N"], m["HIT"]) == (3, 4)


def test_a_goto_with_no_reachable_label_is_an_error() -> None:
    with pytest.raises(OpsSyntaxError) as caught:
        _run(
            Constants(),
            "IF (.TRUE.) THEN",
            "GOTO 40",
            "END IF",
            "DO I = 1, 2",
            "40|CONTINUE",
            "END DO",
        )
    assert caught.value.code == "OPS_GOTO"


@pytest.mark.parametrize(
    ("lines", "code"),
    [
        (("IF (1) X = 2",), "OPS_TYPE"),
        (("DO I = 1, 3, 0", "END DO"), "OPS_DO_STEP"),
    ],
)
def test_control_flow_errors(lines: tuple[str, ...], code: str) -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        _run(Constants(X=0.0), *lines)
    assert caught.value.code == code


@pytest.mark.parametrize(
    ("lines", "construct"),
    [
        (("DO X = 1, 2", "END DO"), "DO variable that is not a local INTEGER"),
        (("DO I = 1, 2.0", "END DO"), "DO loop with non-INTEGER bounds"),
    ],
)
def test_do_loops_this_package_refuses(lines: tuple[str, ...], construct: str) -> None:
    with pytest.raises(OpsUnsupportedError) as caught:
        _run(Constants(X=0.0), *lines)
    assert caught.value.construct == construct
