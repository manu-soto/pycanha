"""The first library routines: INTRP1 and THRMST."""

from __future__ import annotations

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import OpsRuntimeError, OpsUnsupportedError, ThermalModelView
from pycanha.io.esatan.ops.ftypes import FType, Value
from pycanha.io.esatan.ops.routines import default_library
from pycanha.io.esatan.ops.storage import FArray, Ref, Variable

from .blocks import run_block


class Tables:
    """Named scalars and (2, n) arrays given as x1, y1, x2, y2, ..."""

    def __init__(self, arrays: dict[str, list[float]], **values: Value) -> None:
        self.arrays = {
            name: FArray(name, FType.DOUBLE, [(1, 2), (1, len(pairs) // 2)], pairs)
            for name, pairs in arrays.items()
        }
        self.refs: dict[str, Variable] = {}
        for name, value in values.items():
            variable = Variable(name, FType.INTEGER if isinstance(value, int) else FType.DOUBLE)
            variable.set(value)
            self.refs[name] = variable

    def lookup(self, name: str) -> Ref | FArray | None:
        return self.refs.get(name.upper()) or self.arrays.get(name.upper())

    def lookup_applied(self, name: str, args: object) -> Ref | None:
        del name, args
        return None

    def __getitem__(self, name: str) -> Value:
        return self.refs[name].get()


def _run(model: Tables, *lines: str) -> DiagnosticCollector:
    diagnostics = DiagnosticCollector()
    run_block(model, *lines, library=default_library(), diagnostics=diagnostics)
    return diagnostics


# -- INTRP1 --------------------------------------------------------------------


def test_intrp1_of_order_one_is_linear() -> None:
    m = Tables({"CP": [0.0, 1.0, 10.0, 3.0, 20.0, 7.0]}, X=0.0)
    _run(m, "X = INTRP1(5.0D0, CP, 1)")
    assert m["X"] == 2.0
    _run(m, "X = INTRP1(20.0D0, CP, 1)")
    assert m["X"] == 7.0


def test_intrp1_takes_the_extra_point_before_the_interval() -> None:
    # y = x**3 at x = 0..3; order 2 at 1.5 uses the points 0, 1, 2 (not 1, 2, 3):
    # the parabola through (0, 0), (1, 1), (2, 8) is 3x**2 - 2x, 3.75 at 1.5.
    m = Tables({"CUBE": [0.0, 0.0, 1.0, 1.0, 2.0, 8.0, 3.0, 27.0]}, X=0.0)
    _run(m, "X = INTRP1(1.5D0, CUBE, 2)")
    assert m["X"] == pytest.approx(3 * 1.5**2 - 2 * 1.5)
    _run(m, "X = INTRP1(1.5D0, CUBE, 3)")  # every point: exact for a cubic
    assert m["X"] == pytest.approx(1.5**3)


def test_intrp1_near_the_end_keeps_its_points_inside_the_table() -> None:
    # Quadratic through (0, 1), (10, 3), (20, 7): y = 1 + 0.1 x + 0.01 x**2.
    m = Tables({"Q": [0.0, 1.0, 10.0, 3.0, 20.0, 7.0]}, X=0.0)
    _run(m, "X = INTRP1(15.0D0, Q, 2)")
    assert m["X"] == pytest.approx(4.75)


def test_intrp1_out_of_range_order_clamp_and_steps() -> None:
    m = Tables({"CP": [0.0, 1.0, 10.0, 3.0]}, X=0.0)
    diagnostics = _run(m, "X = INTRP1(-5.0D0, CP, 1)")
    assert m["X"] == 1.0
    assert diagnostics.codes() == {"OPS_INTERPOLATION_RANGE"}
    assert diagnostics.items[0].severity.value == "info"  # a note, not a warning
    diagnostics = _run(m, "X = INTRP1(5.0D0, CP, 4)")
    assert m["X"] == 2.0
    assert diagnostics.codes() == {"OPS_INTERPOLATION_ORDER"}
    _run(m, "X = INTRP1(10.0D0, CP, 0)")  # a step: at the last point, the one before
    assert m["X"] == 1.0


@pytest.mark.parametrize(
    ("statement", "construct"),
    [
        ("X = INTRP1(5.0, CP, 1)", "REAL argument for a DOUBLE PRECISION parameter"),
        ("X = INTRP1(5.0D0, ROW, 1)", "INTRP1 on an array that is not (2, n)"),
    ],
)
def test_intrp1_refusals(statement: str, construct: str) -> None:
    m = Tables({"CP": [0.0, 1.0, 10.0, 3.0]}, X=0.0)
    m.arrays["ROW"] = FArray("ROW", FType.DOUBLE, [(1, 4)], [0.0, 1.0, 2.0, 3.0])
    with pytest.raises(OpsUnsupportedError) as caught:
        run_block(m, statement, library=default_library())
    assert caught.value.construct == construct
    # Without a strict collector the statement is reported and skipped.
    diagnostics = _run(m, statement)
    assert [construct in d.message for d in diagnostics.items] == [True]
    assert m["X"] == 0.0


def test_intrp1_needs_increasing_x() -> None:
    m = Tables({"CP": [10.0, 1.0, 0.0, 3.0]}, X=0.0)
    with pytest.raises(OpsRuntimeError) as caught:
        _run(m, "X = INTRP1(5.0D0, CP, 1)")
    assert caught.value.code == "OPS_INTERPOLATION"


def test_intrp1_on_a_pycanha_model() -> None:
    model = ThermalModel("interp")
    node = pcc.tmm.Node(5)
    node.T = 25.0
    model.tmm.add_node(node)
    table = FArray("POWER", FType.DOUBLE, [(1, 2), (1, 2)], [20.0, 1.0, 30.0, 3.0])
    view = ThermalModelView(model, arrays={"POWER": table})
    run_block(view, "QI5 = INTRP1(T5, POWER, 1)", library=default_library())
    assert model.tmm.nodes.get_qi(5) == 2.0


# -- THRMST --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("temperature", "before", "after"),
    [("14.0D0", 0, 1), ("26.0D0", 1, 0), ("20.0D0", 0, 0), ("20.0D0", 1, 1), ("15.0D0", 0, 0)],
)
def test_thermostat(temperature: str, before: int, after: int) -> None:
    m = Tables({}, STATE=before)
    _run(m, f"CALL THRMST({temperature}, 25.0D0, 15.0D0, STATE)")
    assert m["STATE"] == after


def test_thermostat_limits_must_be_ordered() -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        _run(Tables({}, STATE=0), "CALL THRMST(20.0D0, 15.0D0, 25.0D0, STATE)")
    assert caught.value.code == "OPS_THERMOSTAT"
