"""INTERP, INTCY1 and INTCYC against the polynomial through the points the rules pick.

Each expected value names the points of the table its rule uses (the
interval holding X, an odd count taking the point before it, order 0 a step,
the ends outside the table, the period's rules of the cyclic routines) and
evaluates the polynomial through them here.
"""

from __future__ import annotations

import pytest

from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import OpsRuntimeError, OpsUnsupportedError, default_library
from pycanha.io.esatan.ops.ftypes import FType, Value
from pycanha.io.esatan.ops.interpolation import cyclic_point
from pycanha.io.esatan.ops.storage import FArray, Ref, Table, Variable

from .blocks import run_block


class Arrays:
    """Named one-dimensional and (2, n) arrays and a result X."""

    def __init__(self, **arrays: list[float]) -> None:
        self.arrays: dict[str, FArray] = {}
        for name, values in arrays.items():
            if name.startswith("TABLE"):
                self.arrays[name] = Table(name, values)
                continue
            if name.startswith("PAIRS"):
                bounds = [(1, 2), (1, len(values) // 2)]
            else:
                bounds = [(1, len(values))]
            self.arrays[name] = FArray(name, FType.DOUBLE, bounds, values)
        self.x = Variable("X", FType.DOUBLE)

    def lookup(self, name: str) -> Ref | FArray | None:
        return self.x if name.upper() == "X" else self.arrays.get(name.upper())

    def lookup_applied(self, name: str, args: object) -> Ref | None:
        del name, args
        return None


def _value(model: Arrays, statement: str) -> tuple[float, set[str]]:
    diagnostics = DiagnosticCollector()
    run_block(model, statement, library=default_library(), diagnostics=diagnostics)
    return float(model.x.get()), diagnostics.codes()


def _through(x: float, points: list[tuple[float, float]]) -> float:
    """The value at ``x`` of the polynomial through ``points``."""
    total = 0.0
    for i, (xi, yi) in enumerate(points):
        term = yi
        for j, (xj, _yj) in enumerate(points):
            if j != i:
                term *= (x - xj) / (xi - xj)
        total += term
    return total


LIB = {"AX": [0.0, 10.0, 20.0, 40.0], "AY": [1.0, 3.0, 2.0, 6.0]}
CYC = {
    "CYX": [0.0, 100.0, 200.0],
    "CYY": [1.0, 5.0, 3.0],
    "PAIRS": [0.0, 1.0, 100.0, 5.0, 200.0, 3.0],
    "SHX": [0.0, 50.0, 150.0],
    "SHY": [2.0, 4.0, 8.0],
}
A = list(zip(LIB["AX"], LIB["AY"], strict=True))
C = list(zip(CYC["CYX"], CYC["CYY"], strict=True))  # also the pairs of PAIRS
S = list(zip(CYC["SHX"], CYC["SHY"], strict=True))
PERIOD = 200.0

INTERP_CASES = [
    ("INTERP(15.0D0, AX, AY, 1)", _through(15.0, A[1:3])),  # the interval 10 .. 20
    ("INTERP(15.0D0, AX, AY, 2)", _through(15.0, A[0:3])),  # three points: the extra one before
    ("INTERP(15.0D0, AX, AY, 0)", A[1][1]),  # a step: the point at or before X
    ("INTERP(10.0D0, AX, AY, 0)", A[1][1]),
    ("INTERP(30.0D0, AX, AY, 3)", _through(30.0, A)),
    ("INTERP(-5.0D0, AX, AY, 1)", A[0][1]),  # below the table: its first value
    ("INTERP(50.0D0, AX, AY, 1)", A[-1][1]),  # above: its last
    ("INTERP(30.0D0, AX, AY, 7)", _through(30.0, A)),  # the order clamped to 3
]
CYCLIC_CASES = [
    ("INTCYC(0.0D0, CYX, CYY, 1, 200.0D0, 0.0D0)", _through(0.0, C[0:2])),
    (
        "INTCYC(200.0D0, CYX, CYY, 1, 200.0D0, 0.0D0)",
        _through(PERIOD, C[1:3]),
    ),  # one period: the end
    ("INTCYC(400.0D0, CYX, CYY, 1, 200.0D0, 0.0D0)", _through(0.0, C[0:2])),  # two: the start
    ("INTCYC(100.0D0, CYX, CYY, 1, 200.0D0, 0.0D0)", _through(100.0, C[1:3])),
    ("INTCYC(250.0D0, CYX, CYY, 1, 200.0D0, 0.0D0)", _through(250.0 - PERIOD, C[0:2])),
    ("INTCYC(150.0D0, CYX, CYY, 1, 200.0D0, 50.0D0)", _through(PERIOD, C[1:3])),  # X + offset
    ("INTCYC(199.5D0, CYX, CYY, 1, 200.0D0, 0.0D0)", _through(199.5, C[1:3])),
    ("INTCY1(200.0D0, PAIRS, 1, 200.0D0, 0.0D0)", _through(0.0, C[0:2])),  # MOD: the start
    ("INTCY1(400.0D0, PAIRS, 1, 200.0D0, 0.0D0)", _through(0.0, C[0:2])),
    ("INTCYC(200.0D0, CYX, CYY, 0, 200.0D0, 0.0D0)", C[1][1]),  # a step at the last point
    ("INTCYC(50.0D0, CYX, CYY, 0, 200.0D0, 0.0D0)", C[0][1]),
    ("INTCYC(100.0D0, CYX, CYY, 0, 200.0D0, 0.0D0)", C[1][1]),
    ("INTCYC(150.0D0, CYX, CYY, 2, 200.0D0, 0.0D0)", _through(150.0, C)),
    ("INTCYC(175.0D0, SHX, SHY, 1, 200.0D0, 0.0D0)", S[-1][1]),  # past the table's end
    ("INTCYC(-50.0D0, CYX, CYY, 1, 200.0D0, 0.0D0)", _through(-50.0 + PERIOD, C[1:3])),
    ("INTCYC(-200.0D0, CYX, CYY, 1, 200.0D0, 0.0D0)", _through(PERIOD, C[1:3])),
]


@pytest.mark.parametrize(("call", "expected"), INTERP_CASES)
def test_interp_takes_the_points_of_its_rule(call: str, expected: float) -> None:
    assert _value(Arrays(**LIB), f"X = {call}")[0] == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize(("call", "expected"), CYCLIC_CASES)
def test_cyclic_routines_take_the_point_of_their_rule(call: str, expected: float) -> None:
    assert _value(Arrays(**CYC), f"X = {call}")[0] == pytest.approx(expected, rel=1e-14)


def test_out_of_range_and_clamped_orders_are_noted_not_warned() -> None:
    _, codes = _value(Arrays(**LIB), "X = INTERP(50.0D0, AX, AY, 7)")
    assert codes == {"OPS_INTERPOLATION_RANGE", "OPS_INTERPOLATION_ORDER"}


def test_a_period_written_to_fewer_digits_than_the_times_is_not_wrapped() -> None:
    period = 7971.653
    assert cyclic_point(period * (1 + 1e-14), period, keep_first_period=True) == period
    assert cyclic_point(2 * period, period, keep_first_period=True) == 0.0


def test_interp_needs_arrays_of_one_size() -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        _value(Arrays(XS=[0.0, 1.0], YS=[1.0]), "X = INTERP(0.5D0, XS, YS, 1)")
    assert caught.value.code == "OPS_INTERPOLATION"


def test_intcy1_below_zero_is_refused() -> None:
    with pytest.raises(OpsUnsupportedError) as caught:
        run_block(
            Arrays(**CYC),
            "X = INTCY1(-50.0D0, PAIRS, 1, 200.0D0, 0.0D0)",
            library=default_library(),
        )
    assert caught.value.construct == "INTCY1 of a negative argument"


@pytest.mark.parametrize(
    ("statement", "code"),
    [
        ("X = INTCYC(1.0D0, CYX, CYY, 1, 0.0D0, 0.0D0)", "OPS_INTERPOLATION"),
        ("X = INTCYC(1.0D0, CYX, CYY, 1, 100.0D0)", "OPS_CALL"),
    ],
)
def test_cyclic_errors(statement: str, code: str) -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        _value(Arrays(**CYC), statement)
    assert caught.value.code == code


@pytest.mark.parametrize(
    ("call", "change", "expected"),
    [
        ("INTCYC(1.0D0, XS, YS, 1, 4.0D0, 0.0D0)", "YS(2) = 30.0D0", 15.0),
        ("INTCYC(1.0D0, XS, YS, 1, 4.0D0, 0.0D0)", "XS(2) = 1.0D0", 10.0),
        ("INTERP(1.0D0, XS, YS, 1)", "YS(1) = 4.0D0", 7.0),
        ("INTRP1(1.0D0, PAIRS, 1)", "PAIRS(2, 2) = 30.0D0", 15.0),
        ("INTCY1(1.0D0, PAIRS, 1, 4.0D0, 0.0D0)", "PAIRS(1, 2) = 1.0D0", 10.0),
    ],
)
def test_a_table_changed_between_two_calls(call: str, change: str, expected: float) -> None:
    model = Arrays(XS=[0.0, 2.0, 4.0], YS=[0.0, 10.0, 0.0], PAIRS=[0.0, 0.0, 2.0, 10.0, 4.0, 0.0])
    assert _value(model, f"X = {call}")[0] == 5.0
    run_block(model, change, library=default_library())
    assert _value(model, f"X = {call}")[0] == expected


def test_a_table_put_out_of_order_after_a_call_is_refused() -> None:
    model = Arrays(XS=[0.0, 2.0, 4.0], YS=[0.0, 10.0, 0.0])
    call = "X = INTERP(1.0D0, XS, YS, 1)"
    assert _value(model, call)[0] == 5.0
    run_block(model, "XS(2) = 9.0D0", library=default_library())
    with pytest.raises(OpsRuntimeError, match="increasing"):
        _value(model, call)


def test_a_table_is_read_once_while_it_does_not_change(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Arrays(XS=[0.0, 2.0, 4.0], YS=[0.0, 10.0, 0.0])
    read: list[str] = []
    defined_values = FArray.defined_values

    def counted(array: FArray) -> list[Value]:
        read.append(array.name)
        return defined_values(array)

    monkeypatch.setattr(FArray, "defined_values", counted)
    for x, expected in ((1.0, 5.0), (3.0, 5.0), (5.0, 5.0)):
        assert _value(model, f"X = INTCYC({x}D0, XS, YS, 1, 4.0D0, 0.0D0)")[0] == expected
    assert sorted(read) == ["XS", "YS"]


# Up to 10 at 4 and down to 6 at 8.
_PEAK = [0.0, 2.0, 4.0, 10.0, 8.0, 6.0]


@pytest.mark.parametrize("table", ["PAIRS", "TABLE"])
@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ("INTRP1(1.0D0, {0}, 1)", 4.0),
        ("NODFN1(1.0D0, {0}, 1)", 4.0),
        ("NODFN1(2.0D0, {0}, 2)", _through(2.0, [(0.0, 2.0), (4.0, 10.0), (8.0, 6.0)])),
        ("CNDFN1(1.0D0, 5.0D0, {0}, 1)", 8.0),
        ("CNDFN1(1.0D0, 5.0D0, {0}, 0)", 2.0),
        ("INTGL1(2.0D0, 6.0D0, {0})", 16.0 + 18.0),
        ("INTGL1(6.0D0, 2.0D0, {0})", -34.0),
        ("INTGL1(-1.0D0, 0.0D0, {0})", 2.0),
        ("CNDFN3(2.0D0, 6.0D0, {0})", 8.5),
        ("CNDFN3(6.0D0, 2.0D0, {0})", 8.5),
        ("CNDFN3(3.0D0, 3.0D0, {0})", 8.0),
        ("CNDFN3(3.0D0, 3.0D0 + 1.0D-9, {0})", 8.0 + 1e-9),
        ("CNDFN3(-2.0D0, 2.0D0, {0})", (4.0 + 8.0) / 4.0),
        ("CNDFN3(9.0D0, 12.0D0, {0})", 6.0),
    ],
)
def test_functions_of_a_temperature(table: str, call: str, expected: float) -> None:
    value, codes = _value(Arrays(**{table: _PEAK}), f"X = {call.format(table)}")
    assert value == pytest.approx(expected, rel=1e-13)
    assert not codes - {"OPS_INTERPOLATION_RANGE"}


@pytest.mark.parametrize(
    "statement", ["X = TABLE(2, 1)", "X = INTCY1(1.0D0, TABLE, 1, 8.0D0, 0.0D0)"]
)
def test_a_table_goes_to_the_routines_that_interpolate_in_it_alone(statement: str) -> None:
    with pytest.raises(OpsUnsupportedError, match="TABLE"):
        run_block(Arrays(TABLE=_PEAK), statement, library=default_library())


def test_a_table_out_of_order_has_no_mean() -> None:
    with pytest.raises(OpsRuntimeError, match="increasing"):
        _value(Arrays(PAIRS=[0.0, 1.0, 0.0, 2.0]), "X = CNDFN3(0.0D0, 1.0D0, PAIRS)")
