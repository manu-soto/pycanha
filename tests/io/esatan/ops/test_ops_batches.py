"""Simple assignments run together give what they give one by one.

Each case runs the same statements twice, at the same times: as they are, and
with no batch at all.  The loads must be the same to the last bit after every
run, also one that ends in an error, and so must the errors and what is said.
``together`` counts the batches that did run at once, so a case cannot pass
because everything went one by one.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import (
    ThermalModelView,
    batches,
    default_library,
    parse_block,
)
from pycanha.io.esatan.ops.batches import Batch
from pycanha.io.esatan.ops.ftypes import FType
from pycanha.io.esatan.ops.interpreter import Interpreter, _literal, _Once
from pycanha.io.esatan.ops.library import Routine
from pycanha.io.esatan.ops.storage import FArray, Ref
from pycanha.io.esatan.ops.subroutines import define, parse_subroutines

from .blocks import fixed_form

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pycanha.io.esatan.ops.ftypes import Value

NODES = range(1, 13)
BOUNDARY = 12
ORBIT = [0.0, 700.0, 1900.0, 3100.0, 4300.0, 6000.0]
#: One table for each node, its last value the first.
TABLES = {n: [1.7 * n, 0.3 / n, 11.1, -0.0, n / 7.0, 1.7 * n] for n in NODES}
#: Between points, on one, at both ends, past a period, before zero.
TIMES = (0.0, 0.1, 700.0, 1234.5, 3099.999, 6000.0, 6000.1, 12000.0, 20000.7, -55.5)
LOADS = ("qs", "qa", "qe", "qi", "qr")


class Ran(NamedTuple):
    """What the runs of some statements left."""

    loads: list[list[str]]
    """After each run, the bits of every load of every node."""
    errors: list[str]
    """How each run ended: the error, or nothing."""
    said: list[tuple[Any, ...]]
    together: int


def _view(control: dict[str, Value], period: float) -> ThermalModelView:
    tm = ThermalModel("batches")
    for number in NODES:
        node = pcc.tmm.Node(number)
        if number == BOUNDARY:
            node.type = pcc.tmm.NodeType.BOUNDARY
        tm.tmm.add_node(node)
    panel = tm.tmm.add_submodel("panel")
    tm.tmm.add_node(pcc.tmm.Node(1), submodel=panel)
    tm.tmm.parameters.add_parameter("PERIOD", period)
    arrays = {f"AL{n}": FArray(f"AL{n}", FType.DOUBLE, [(1, 6)], ys) for n, ys in TABLES.items()}
    arrays["ORBTIM"] = FArray("ORBTIM", FType.DOUBLE, [(1, 6)], ORBIT)
    return ThermalModelView(tm, arrays=arrays, control=control)


def _run(
    lines: Sequence[str],
    *,
    alone: bool,
    routines: Sequence[str] = (),
    before: Callable[[Interpreter, ThermalModelView, int], None] | None = None,
    period: float = 6000.0,
    mismatch: Literal["refuse", "convert"] = "refuse",
) -> Ran:
    """``before`` is called before each run, with the number of those already done."""
    _literal.cache_clear()  # It would say of a literal only the first time.
    control: dict[str, Value] = {"TIMEM": 0.0}
    view = _view(control, period)
    diagnostics = DiagnosticCollector()
    interpreter = Interpreter(
        view, library=default_library(), diagnostics=diagnostics, argument_mismatch=mismatch
    )
    if routines:
        define(interpreter, parse_subroutines(fixed_form(*routines)))
    block = parse_block(fixed_form(*lines), name="$VARIABLES1")
    loads: list[list[str]] = []
    errors: list[str] = []
    done: list[bool] = []
    run = Batch.run

    def counted(batch: Batch, *args: Any) -> bool:
        done.append(run(batch, *args))
        return done[-1]

    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        patch.setattr(Batch, "run", counted)
        if alone:
            patch.setattr(batches, "SHORTEST", 1_000_000)
        for i, time in enumerate(TIMES):
            control["TIMEM"] = time
            if before is not None:
                before(interpreter, view, i)
            errors.append("")
            try:
                interpreter.run(block)
            except Exception as error:
                errors[-1] = f"{type(error).__name__}: {error}"
            now = interpreter.model
            assert isinstance(now, ThermalModelView)
            of_nodes = [getattr(now.tmm.nodes, f"get_{q}")(n).hex() for q in LOADS for n in NODES]
            lookup: Any = now.lookup
            of_panel = [lookup(f"{q.upper()}:panel:1").get().hex() for q in LOADS]
            loads.append(of_nodes + of_panel)
    said: list[tuple[Any, ...]] = [(d.severity, d.code, d.message, d.line) for d in diagnostics]
    said += [(str(w.message),) for w in warned]
    return Ran(loads, errors, said, sum(done))


def _same(lines: Sequence[str], **options: Any) -> Ran:
    """The runs of ``lines`` as they are, once found the same as one by one."""
    ran, alone = _run(lines, alone=False, **options), _run(lines, alone=True, **options)
    assert alone.together == 0
    assert ran.loads == alone.loads
    assert ran.errors == alone.errors
    assert ran.said == alone.said
    return ran


def _cyclic(order: int = 1, quantity: str = "QA", routine: str = "INTCYC") -> list[str]:
    rest = ", PERIOD, 0.0D0" if routine == "INTCYC" else ""
    return [f"{quantity}{n} = {routine}(TIMEM, ORBTIM, AL{n}, {order}{rest})" for n in NODES]


LITERALS = [
    *("QS1 = 531.591019", "QS2 = -0.0D0", "QS3 = 1 / 3", "QS4 = 1.0D0 / 3", "QS5 = 2.5E-3 * 4"),
    *("QE6 = -(7.1D0 + 2) ** 2", "QI:panel:1 = 8.25D0", "QR7 = 0.1", "QI7 = +3", "QS1 = 0.7"),
]


def test_literals_and_tables_mixed() -> None:
    lines = [line for pair in zip(_cyclic(), LITERALS, strict=False) for line in pair]
    assert _same(lines).together == len(TIMES) - 1  # The first goes one by one.


@pytest.mark.parametrize("order", [0, 1, 2, 3, 5])
def test_every_order(order: int) -> None:
    assert _same(_cyclic(order)).together == len(TIMES) - 1


def test_calls_that_differ_in_more_than_the_table() -> None:
    lines = _cyclic()
    lines[3] = lines[3].replace("0.0D0", "500.0D0")
    lines[4] = lines[4].replace("TIMEM", "PERIOD")
    lines[5] = lines[5].replace(" 1,", " 3,")
    lines[6] = lines[6].replace("PERIOD", "4300.0D0")
    assert _same(lines).together == len(TIMES) - 1


def test_a_point_outside_the_tables_is_told_for_each_statement() -> None:
    """INTERP takes the end value there, and notes it with the point: the last four times."""
    ran = _same(_cyclic(routine="INTERP", quantity="QI"))
    assert ran.together == len(TIMES) - 1 - 4
    assert len(ran.said) == 4 * len(NODES)


def test_an_element_a_block_sets() -> None:
    ran = _same([*_cyclic(), "IF (TIMEM .GT. 1000.0D0) AL3(4) = TIMEM"])
    assert ran.together == len(TIMES) - 1


def test_a_local_of_the_name_of_an_argument() -> None:
    """PERIOD is the routine's own there, another at each call."""
    routines = ["SUBROUTINE ORBIT(PERIOD)", "DOUBLE PRECISION PERIOD", *_cyclic(), "END"]
    lines = ["CALL ORBIT(6000.0D0)", "CALL ORBIT(6500.0D0 + TIMEM)"]
    assert _same(lines, routines=routines).together == 0


def test_a_routine_called_twice() -> None:
    routines = ["SUBROUTINE ORBIT", *_cyclic(), "RETURN", "END"]
    ran = _same(["CALL ORBIT", "QA1 = QA1 * 2", "CALL ORBIT"], routines=routines)
    assert ran.together == 2 * len(TIMES) - 1


def test_a_goto_into_the_statements() -> None:
    """Those before the label do not run; those from it on do."""
    first, second = _cyclic(), _cyclic(2)
    lines = [
        "IF (TIMEM .GT. 1000.0D0) GOTO 20",
        *first,
        "QS1 = 1.0D0",
        "20|" + second[0],
        *second[1:],
    ]
    later = sum(time > 1000.0 for time in TIMES)
    assert _same(lines).together == 2 * (len(TIMES) - 1) - later


def test_a_load_that_another_statement_gives_is_no_argument() -> None:
    """QI2 is the X of QA1 .. QA12: they read the value that the statement before gives it."""
    lines = [*LITERALS, "QI2 = TIMEM / 7", *(line.replace("TIMEM", "QI2") for line in _cyclic())]
    assert _same(lines).together == len(TIMES) - 1  # That of the literals.


@pytest.mark.parametrize("literal", ["1.0E400", "1.0E39", "1.0E30 * 1.0E30"])
@pytest.mark.parametrize("skipped", [True, False])
def test_a_literal_with_no_value(literal: str, *, skipped: bool) -> None:
    """It is only read if its statement runs; the loads before it are given then."""
    lines = [*(f"QS{n} = {n}.0D0" for n in NODES), f"QE3 = {literal}", "20|CONTINUE"]
    ran = _same(["GOTO 20", *lines] if skipped else lines)
    assert ran.together == (0 if skipped else len(TIMES) - 1)
    assert not (skipped and (any(ran.errors) or ran.said))


def test_a_division_by_zero() -> None:
    ran = _same([*_cyclic(), "QS1 = 1 / 0", *_cyclic(2, "QE")])
    assert ran.together == len(TIMES) - 1
    assert all(ran.errors)


@pytest.mark.parametrize("own", ["PERIOD", "QA3", "QS3", "AL3", "INTCYC"])
def test_a_dummy_argument_of_a_name_the_statements_use(own: str) -> None:
    """The name is the routine's own there: neither a load nor anything of the model."""
    literals = [f"QS{n} = {n}.0D0" for n in NODES]
    routines = ["SUBROUTINE ORBIT(" + own + ")", f"DOUBLE PRECISION {own}", *_cyclic(), *literals]
    ran = _same(["CALL ORBIT(QE5)", "QE5 = 5000.0D0 + TIMEM"], routines=[*routines, "END"])
    assert ran.together == 0


def test_a_parameter_of_the_name_of_an_argument() -> None:
    routines = ["SUBROUTINE ORBIT", "PARAMETER (PERIOD = 5000.0D0)", *_cyclic(), "END"]
    assert _same(["CALL ORBIT"], routines=routines).together == 0


@pytest.mark.parametrize(
    "call", ["INTCYC(TIMEM, ORBTIM, AL3, 1, PERIOD)", "INTCYC(TIMEM, AL3)", "INTERP(TIMEM, AL3, 1)"]
)
def test_a_call_with_too_few_arguments(call: str) -> None:
    lines = _cyclic()
    lines[10] = f"QA11 = {call}"
    assert all(_same(lines).errors)


def test_an_argument_that_overflows() -> None:
    """The period is infinite, a REAL: numpy says so of each statement at each run."""
    lines = [line.replace("PERIOD", "1.0E30 * 1.0E30") for line in _cyclic()]
    ran = _same(lines, mismatch="convert")
    assert ran.together == 0
    told = [message for message, *rest in ran.said if not rest]
    assert len([m for m in told if "overflow" in m]) == len(NODES) * len(TIMES)


def test_tables_with_no_number_or_an_infinite_one() -> None:
    def lose(_: Interpreter, view: ThermalModelView, i: int) -> None:
        view.arrays["AL3"].store(2, float("nan"))
        view.arrays["AL4"].store(2, float("inf") if i > 4 else 1.0)

    ran = _same([*_cyclic(), *_cyclic(2, "QE")], before=lose)
    assert 4 <= ran.together < len(TIMES) - 1
    assert not ran.said


def test_a_view_that_gives_names_its_own_way() -> None:
    class Own(ThermalModelView):
        def lookup(self, name: str) -> Ref | FArray | None:
            return super().lookup("AL1" if name == "OWN" else name)

    def change(interpreter: Interpreter, view: ThermalModelView, i: int) -> None:
        if i == 2:
            interpreter.model = Own(view.tmm, arrays=view.arrays, control=view.control)

    ran = _same([*_cyclic(), "QE1 = INTCYC(TIMEM, ORBTIM, OWN, 1, PERIOD, 0.0D0)"], before=change)
    assert ran.together == 1
    assert [bool(error) for error in ran.errors] == [i < 2 for i in range(len(TIMES))]


def test_a_table_of_another_size() -> None:
    def shorten(_: Interpreter, view: ThermalModelView, i: int) -> None:
        if i == 0:
            view.arrays["AL9"] = FArray("AL9", FType.DOUBLE, [(1, 5)], TABLES[9][:5])

    ran = _same(_cyclic(), before=shorten)
    assert all("line 9: " in error for error in ran.errors)


def test_an_argument_with_no_remainder() -> None:
    """TIMEM is infinite from the fifth run on: a ValueError, from the first call."""

    def lose(_: Interpreter, view: ThermalModelView, i: int) -> None:
        if i > 3:
            view.control["TIMEM"] = float("inf")

    ran = _same([*LITERALS, *_cyclic()], before=lose)
    assert ran.errors[3:5] == ["", "ValueError: math domain error"]


def test_a_node_that_is_no_longer_there() -> None:
    def remove(_: Interpreter, view: ThermalModelView, i: int) -> None:
        if i == 3:
            view.tmm.nodes.remove_node(5)

    ran = _same(_cyclic(), before=remove)
    assert ran.together == 2
    assert ran.errors[3] == "OpsRuntimeError: line 5: [OPS_UNKNOWN_NODE] node 5 does not exist"


def test_an_error_comes_from_its_statement() -> None:
    """AL9 loses a value at the fourth run, and has it again at the sixth."""

    def lose(_: Interpreter, view: ThermalModelView, i: int) -> None:
        if i in (3, 5):
            value = None if i == 3 else 11.1
            view.arrays["AL9"].store(2, value)  # type: ignore[arg-type]

    ran = _same(_cyclic(), before=lose)
    assert ran.together == len(TIMES) - 1 - 2
    assert ran.errors[4].endswith("line 9: [OPS_UNDEFINED] element 3 of array AL9 has no value")


def _replace(interpreter: Interpreter, view: ThermalModelView, what: str) -> None:
    if what == "table":
        view.arrays["AL3"] = FArray("AL3", FType.DOUBLE, [(1, 6)], [9.0] * 6)
    elif what == "table in another case":
        view.arrays["Al3"] = FArray("Al3", FType.DOUBLE, [(1, 6)], [9.0] * 6)
    elif what == "abscissae":
        view.arrays["ORBTIM"] = FArray("ORBTIM", FType.DOUBLE, [(1, 6)], [2 * x for x in ORBIT])
    elif what == "array of the routine's name":
        del view.arrays["AL12"]
        view.arrays["INTCYC"] = FArray("INTCYC", FType.DOUBLE, [(1, 6)], ORBIT)
    elif what == "library":
        interpreter.library = default_library()
        _replace(interpreter, view, "routine")
    elif what == "routine":
        old = interpreter.library.get("INTCYC")
        assert old is not None
        new = Routine("INTCYC", old.params, lambda *_: 42.0, result=old.result, doc="Another")
        interpreter.library.register(new, replace=True)
    elif what == "constant":
        view.tmm.parameters.add_parameter("AL3", 1.0)
        view.refresh()
    elif what == "model":
        interpreter.model = _view(view.control, 5000.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("when", [0, 4])
@pytest.mark.parametrize(
    ("what", "together"),
    [
        *(("table", 1), ("table in another case", 1), ("abscissae", 1)),
        ("array of the routine's name", 0),
        *(("library", 0), ("routine", 0), ("constant", 0), ("model", 1)),
    ],
)
def test_a_name_that_is_something_else(what: str, together: int, when: int) -> None:
    """From the run ``when`` on: that run goes one by one, and the next together if they can."""

    def change(interpreter: Interpreter, view: ThermalModelView, i: int) -> None:
        if i == when:
            _replace(interpreter, view, what)

    lines = [line.replace("AL3,", "Al3,") for line in _cyclic()[:11]]
    ran = _same(lines, before=change)
    assert ran.together == max(when - 1, 0) + together * (len(TIMES) - when - 1)


@pytest.mark.parametrize("when", [0, 4])
def test_a_followed_load_is_told_as_given(when: int) -> None:
    told: list[tuple[str | int, ...]] = []

    def follow(_: Interpreter, view: ThermalModelView, i: int) -> None:
        if i == when:
            view.follow({("QA", 5)}, told.append)

    ran = _same(_cyclic(), before=follow)
    assert ran.together == max(when - 1, 0)  # Neither side of QA5 has eight.
    assert told == [("QA", 5)] * (2 * (len(TIMES) - when))


def test_a_conversion_is_told_for_each_statement() -> None:
    """Also when the first run ended before most of them."""

    def lose(_: Interpreter, view: ThermalModelView, i: int) -> None:
        view.arrays["AL6"].store(2, None if i == 0 else 11.1)  # type: ignore[arg-type]

    ran = _same(_cyclic(), before=lose, period=6000, mismatch="convert")
    assert ran.together == len(TIMES) - 2
    assert len(ran.said) == len(NODES)


def test_a_conversion_only_at_some_runs() -> None:
    """PERIOD is a DOUBLE PRECISION of the block until the time passes 1000 s."""
    lines = ["IF (TIMEM .GT. 1.0D3) GOTO 10", "PARAMETER (PERIOD = 6.0D3)", "10|CONTINUE"]
    ran = _same([*lines, *_cyclic()], period=6000, mismatch="convert")
    assert ran.together == sum(time > 1000.0 for time in TIMES) - 1
    assert len(ran.said) == len(NODES)


def test_an_argument_that_is_refused_until_it_may_be_converted() -> None:
    def convert(interpreter: Interpreter, _: ThermalModelView, i: int) -> None:
        if i == 3:
            interpreter.argument_mismatch = "convert"

    ran = _same(_cyclic(), before=convert, period=6000)
    assert ran.together == len(TIMES) - 4
    assert len(ran.said) == 2 * len(NODES)  # First that each is skipped, then that it converts.


@pytest.mark.parametrize(
    "last", ["QA1 = 2.0D0", "QA1 = INTCYC(TIMEM, ORBTIM, AL7, 2, PERIOD, 0.0D0)"]
)
def test_the_last_value_given_to_a_load_stays(last: str) -> None:
    ran = _same(["QA1 = 3.0D0", *_cyclic(), last])
    assert ran.together == len(TIMES) - 1
    if last == "QA1 = 2.0D0":
        assert {loads[len(NODES)] for loads in ran.loads} == {(2.0).hex()}


def test_a_load_read_between_its_two_values() -> None:
    """QA1 is taken at 1 s and QA2 at 900 s, whatever batch gives the second value of QI2."""
    at = "INTCYC(QI2, ORBTIM, AL{0}, 1, PERIOD, 0.0D0)"
    lines = ["QI2 = 1.0D0", "QA1 = " + at.format(1), "QI2 = 900.0D0", *LITERALS]
    ran = _same([*lines, "QA2 = " + at.format(2)])
    assert ran.together == len(TIMES) - 1
    assert len({tuple(loads) for loads in ran.loads}) == 1


def test_nodes_of_the_same_number_in_two_models() -> None:
    of_panel = "QI:panel:1 = INTCYC(TIMEM, ORBTIM, AL5, 1, PERIOD, 0.0D0)"
    ran = _same(["QI1 = 4.0D0", of_panel, *LITERALS[:6], "QI1 = 6.0D0"])
    assert ran.together == len(TIMES) - 1
    assert {loads[3 * len(NODES)] for loads in ran.loads} == {(6.0).hex()}


def test_a_model_put_back_as_it_was() -> None:
    """The loads the state restores, of nodes with none too, are given again at the next run."""
    found: list[pcc.tmm.ModelState] = []

    def restore(_: Interpreter, view: ThermalModelView, i: int) -> None:
        if i % (2 * len(TIMES)) == 0:
            found.append(pcc.tmm.ModelState(view.tmm))
        found[-1].restore(view.tmm)
        assert view.tmm.nodes.get_qa(3) == 0.0

    assert _same(_cyclic(), before=restore).together == len(TIMES) - 1


def test_names_in_lower_case() -> None:
    lines = [line.lower() for line in (*_cyclic(), *_cyclic(2, "QE", "INTERP"))]
    assert _same(lines, before=_inside).together == len(TIMES) - 1


def _inside(_: Interpreter, view: ThermalModelView, i: int) -> None:
    """A time of the tables at every run."""
    view.control["TIMEM"] = 600.0 * i


def test_an_order_the_tables_are_short_for() -> None:
    """INTERP lowers it, and says so for each statement."""
    ran = _same(_cyclic(9, routine="INTERP"), before=_inside)
    assert ran.together == 0
    assert ran.said


def test_a_call_with_too_many_arguments() -> None:
    lines = _cyclic(routine="INTERP")
    lines[10] = lines[10].replace(")", ", 0.0D0)")
    ran = _same(lines, before=_inside)
    assert all("line 11: " in error for error in ran.errors)


def test_a_period_below_zero() -> None:
    ran = _same(_cyclic(), period=-1.0)
    assert ran.together == 0
    assert all("line 1: " in error for error in ran.errors)


def test_abscissae_out_of_order() -> None:
    def swap(_: Interpreter, view: ThermalModelView, i: int) -> None:
        if i == 3:
            view.arrays["ORBTIM"].store(2, 200.0)

    ran = _same(_cyclic(), before=swap)
    assert ran.together == 2
    assert [bool(error) for error in ran.errors] == [i > 2 for i in range(len(TIMES))]


def test_the_statements_of_a_loop() -> None:
    ran = _same(["DO 10 I = 1, 3", *_cyclic(), "10|CONTINUE"])
    assert ran.together == 3 * len(TIMES) - 1


def test_the_statements_of_a_condition_and_after_a_return() -> None:
    late = sum(time > 1000.0 for time in TIMES)
    lines = ["IF (TIMEM .GT. 1.0D3) THEN", *_cyclic(), "END IF", *_cyclic(2, "QE")]
    ran = _same([*lines, "IF (TIMEM .GT. 1.0D3) RETURN", *_cyclic(3, "QS")])
    assert ran.together == (late - 1) + (len(TIMES) - 1) + (len(TIMES) - late - 1)


def test_what_is_kept_of_an_object_is_of_no_other() -> None:
    """Nothing else holds each object: the next would have its identity were it let go."""
    kept = _Once(list)
    assert [kept((n, n)) for n in range(100)] == [[n, n] for n in range(100)]
