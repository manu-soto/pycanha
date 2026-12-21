"""HEATER_DEFINE, HEATER_QR_DEFINE, HEATER_RESET and HEATER_STATUS as native heaters.

Every expected value is worked out here: the heater a call defines, field by
field, and the fixed points of small networks (a proportional band, a set
point) that the solvers reach with the heater and no block of the deck's.
"""

from __future__ import annotations

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import (
    OpsRuntimeError,
    OpsUnsupportedError,
    ThermalModelView,
    parse_block,
)
from pycanha.io.esatan.ops.ftypes import FType, Value
from pycanha.io.esatan.ops.heaters import TABLE_PREFIX
from pycanha.io.esatan.ops.routines import default_library
from pycanha.io.esatan.ops.run import OpsRun
from pycanha.io.esatan.ops.storage import FArray

from .blocks import fixed_form, run_block

TABS = 273.15
STEFAN = 5.670374419e-08

needs_heaters = pytest.mark.skipif(
    not hasattr(pcc.tmm, "Heaters"), reason="pycanha-core without native heaters"
)
pytestmark = needs_heaters


def _model() -> tuple[ThermalModel, ThermalModelView]:
    """Nodes 1-3 (diffusive, 100 J/K, 20 deg C) and the sink 9 at 0 deg C: 2 W/K from node 1,
    1 W/K from the others."""
    tm = ThermalModel("heaters")
    sink = pcc.tmm.Node(9)
    sink.T, sink.type = TABS, pcc.tmm.NodeType.BOUNDARY
    tm.tmm.add_node(sink)
    for number in (1, 2, 3):
        node = pcc.tmm.Node(number)
        node.T, node.C = 20.0 + TABS, 100.0
        tm.tmm.add_node(node)
        tm.tmm.add_conductive_coupling(number, 9, 2.0 if number == 1 else 1.0)
    for name in ("HTM", "HPW", "HTO", "HDC"):
        tm.tmm.parameters.add_parameter(name, 0.0)
    for name in ("HST", "HNS"):
        tm.tmm.parameters.add_parameter(name, 0)
    arrays = {
        "FAC": FArray("FAC", FType.DOUBLE, [(1, 2)], [0.25, 0.75]),
        "LAW": FArray("LAW", FType.DOUBLE, [(1, 2), (1, 2)], [0.0, 10.0, 100.0, 30.0]),
    }
    control: dict[str, Value] = {"STEFAN": STEFAN}
    view = ThermalModelView(tm, arrays=arrays, control=control, temperature_offset=TABS)
    return tm, view


def _define(routine: str = "HEATER_DEFINE", **fields: str) -> str:
    """A HEATER_DEFINE call: on 5, off 8 deg C on node 1, 40 W, on/off, steady proportional."""
    args = {
        "name": "'H1'",
        "temp": "'#1'",
        "on": "5.0D0",
        "off": "8.0D0",
        "method": "1",
        "load": "'#1'",
        "factors": "0",
        "depend": "0",
        "power": "40.0D0",
        "var": "0",
        "period": "0.0D0",
        "mult": "1.0D0",
        "mode_tr": "1",
        "init": "0",
        "mode_ss": "2",
        "frac": "0.0D0",
        "damp": "1.0D0",
        "setp": "0.0D0",
    }
    args.update(fields)
    return f"CALL {routine}(" + ", ".join(args.values()) + ")"


def _block(view: ThermalModelView, *lines: str) -> None:
    """Run the statements as a block with the library routines."""
    run_block(view, *lines, library=default_library())


def _status(name: str = "H1") -> str:
    return f"CALL HEATER_STATUS('{name}', CURRENT, HTM, HST, HPW, HNS, HTO, HDC)"


def _run_deck(
    tm: ThermalModel,
    view: ThermalModelView,
    initial: str,
    *execution: str,
    variables1: tuple[str, ...] = (),
) -> None:
    blocks = {
        "$INITIAL": parse_block(fixed_form(initial), name="$INITIAL"),
        "$EXECUTION": parse_block(fixed_form(*execution), name="$EXECUTION"),
    }
    if variables1:
        blocks["$VARIABLES1"] = parse_block(fixed_form(*variables1), name="$VARIABLES1")
    OpsRun(tm, view, blocks, diagnostics=DiagnosticCollector(strict=True)).run()


def test_heater_define_gives_a_native_heater() -> None:
    tm, view = _model()
    _block(view, _define(temp="'#3,1'", load="'#3,2'", factors="FAC", method="3"))
    heater = tm.tmm.heaters.thermostat("H1")
    assert heater is not None
    assert heater.nodes.sensors == [1, 3]
    assert heater.nodes.measure == pcc.tmm.MeasureMethod.MAXIMUM
    # The factors follow the load nodes in ascending number.
    assert heater.nodes.loads == [2, 3]
    assert heater.nodes.factors == [0.25, 0.75]
    assert heater.nodes.load == pcc.tmm.HeaterLoad.QI
    assert heater.on_temperature == 5.0 + TABS
    assert heater.off_temperature == 8.0 + TABS
    assert heater.power == 40.0
    assert heater.transient_mode == pcc.tmm.TransientMode.ON_OFF
    assert heater.steady_mode == pcc.tmm.SteadyMode.PROPORTIONAL

    _block(
        view,
        _define("HEATER_QR_DEFINE", name="'H2'", mode_tr="2", init="1", mode_ss="3", setp="12.5D0"),
    )
    other = tm.tmm.heaters.thermostat("H2")
    assert other is not None
    assert other.nodes.load == pcc.tmm.HeaterLoad.QR
    assert other.transient_mode == pcc.tmm.TransientMode.PROPORTIONAL
    assert other.initially_on
    assert other.steady_mode == pcc.tmm.SteadyMode.SET_POINT
    assert other.steady_set_point == 12.5 + TABS


@pytest.mark.parametrize(
    ("depend", "kind", "interpolation", "offset", "period"),
    [
        ("1", "TIME", "LINEAR", 0.0, 0.0),
        ("2", "TIME", "LINEAR", 0.0, 60.0),
        ("3", "LOAD_TEMPERATURE", "LINEAR", TABS, 0.0),
        ("5", "TIME", "NEAREST_LOWER", 0.0, 0.0),
        ("6", "TIME", "NEAREST_LOWER", 0.0, 60.0),
        ("7", "LOAD_TEMPERATURE", "NEAREST_LOWER", TABS, 0.0),
    ],
)
def test_a_load_array_becomes_a_table(
    depend: str, kind: str, interpolation: str, offset: float, period: float
) -> None:
    tm, view = _model()
    _block(view, _define(depend=depend, var="LAW", period="60.0D0"))
    heater = tm.tmm.heaters.thermostat("H1")
    assert heater is not None
    assert heater.power_dependence == getattr(pcc.tmm.PowerDependence, kind)
    assert heater.power_table == TABLE_PREFIX + "H1"
    assert heater.power_period == period
    table = tm.tmm.parameters.table(heater.power_table).lookup_table
    assert list(table.x) == [0.0 + offset, 100.0 + offset]
    assert list(table.y) == [10.0, 30.0]
    assert table.interpolation_method == getattr(pcc.tmm.InterpolationMethod, interpolation)


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"depend": "4", "var": "LAW"}, OpsUnsupportedError),
        ({"mode_tr": "3"}, OpsRuntimeError),
        ({"mode_ss": "4"}, OpsRuntimeError),
        ({"method": "0"}, OpsRuntimeError),
        ({"temp": "'#7'"}, OpsRuntimeError),
        ({"on": "9.0D0"}, OpsRuntimeError),
        ({"factors": "1"}, OpsRuntimeError),
    ],
)
def test_what_heater_define_refuses(fields: dict[str, str], error: type[Exception]) -> None:
    _, view = _model()
    with pytest.raises(error):
        _block(view, _define(**fields))


def test_status_before_and_after_a_steady_solution() -> None:
    tm, view = _model()
    _block(view, _define(mode_ss="1", frac="0.5D0"), _status())
    parameters = tm.tmm.parameters
    assert [parameters.get_parameter(n) for n in ("HTM", "HST", "HPW", "HNS")] == [0.0, 0, 0.0, 0]
    _run_deck(
        tm,
        view,
        _define(mode_ss="1", frac="0.5D0"),
        "RELXCA = 1.0D-10",
        "NLOOP = 500",
        "CALL SOLVFM",
    )
    _block(view, _status())
    # 20 W on 2 W/K to 0 deg C.
    assert tm.tmm.nodes.get_T(1) == pytest.approx(10.0 + TABS, abs=1e-8)
    assert parameters.get_parameter("HTM") == pytest.approx(10.0, abs=1e-8)
    assert parameters.get_parameter("HST") == 1
    assert parameters.get_parameter("HPW") == pytest.approx(20.0)
    assert parameters.get_parameter("HDC") == pytest.approx(0.5)


def test_a_steady_set_point_through_solvfm() -> None:
    tm, view = _model()
    _run_deck(
        tm,
        view,
        _define(mode_ss="3", setp="15.0D0"),
        "RELXCA = 1.0D-10",
        "NLOOP = 500",
        "CALL SOLVFM",
    )
    assert tm.tmm.nodes.get_T(1) == 15.0 + TABS
    assert tm.tmm.heaters.status("H1").power == pytest.approx(30.0, abs=1e-8)


def test_a_proportional_heater_through_slcrnc() -> None:
    tm, view = _model()
    # 40 W over the 5-8 deg C band on 2 W/K: 2 T = 40 (8 - T) / 3.
    expected = 320.0 / 46.0
    _run_deck(
        tm,
        view,
        _define(mode_tr="2"),
        "TIMEO = 0.0D0",
        "TIMEND = 3000.0D0",
        "DTIMEI = 10.0D0",
        "OUTINT = 3000.0D0",
        "RELXCA = 1.0D-10",
        "NLOOP = 200",
        "CALL SLCRNC",
    )
    assert tm.tmm.nodes.get_T(1) - TABS == pytest.approx(expected, abs=1e-6)
    status = tm.tmm.heaters.status("H1")
    # Off until the node cools from 20 deg C into the band, about 46 s.
    assert status.switch_ons == 1
    assert 0.95 < status.duty_cycle < 1.0


@pytest.mark.parametrize("solver", ["SOLVFM", "SLCRNC"])
def test_the_first_variables1_sees_the_evaluated_heater(solver: str) -> None:
    """ESATAN updates its heaters at the top of every $VARIABLES1, the first of a solution too."""
    tm, view = _model()
    tm.tmm.nodes.set_T(1, 2.0 + TABS)  # below the on temperature: on, 40 W
    tm.tmm.parameters.add_parameter("NCALL", 0)
    view.refresh()
    transient = ("TIMEO = 0.0D0", "TIMEND = 10.0D0", "DTIMEI = 10.0D0", "OUTINT = 10.0D0")
    _run_deck(
        tm,
        view,
        _define(mode_ss="1", frac="1.0D0"),
        *(transient if solver == "SLCRNC" else ()),
        "RELXCA = 1.0D-10",
        "NLOOP = 500",
        f"CALL {solver}",
        variables1=("IF (NCALL .EQ. 0) " + _status(), "NCALL = NCALL + 1"),
    )
    parameters = tm.tmm.parameters
    assert parameters.get_parameter("HPW") == 40.0
    assert parameters.get_parameter("HST") == 1
    assert parameters.get_parameter("HTM") == pytest.approx(2.0)


def test_heater_reset_zeroes_the_totals() -> None:
    tm, view = _model()
    _block(view, _define(), _define(name="'H2'"))
    view.control["TIMEN"] = 50.0
    _block(view, "CALL HEATER_RESET(' ', CURRENT)")
    assert all(tm.tmm.heaters.status(n).switch_ons == 0 for n in ("H1", "H2"))
    with pytest.raises(OpsRuntimeError):
        _block(view, "CALL HEATER_RESET('NONE', CURRENT)")
