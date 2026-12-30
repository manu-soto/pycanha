"""The thermal model in the file of a scenario."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc
import pytest

import pycanha as pc
from pycanha import scenario as sc
from pycanha.tmm import keys

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = pytest.mark.skipif(
    not hasattr(pcc.tmm, "ThermostatHeater"), reason="this pycanha-core has no native heaters"
)

Origin = pcc.parameters.Origin
Attribute = pcc.tmm.NodeAttribute
NodeType = pcc.tmm.NodeType
MAKERS = {
    "conductive": Origin.CONDUCTION_BUILDER,
    "radiative": Origin.RADIATIVE,
}


def _numbers(*values: int) -> Any:
    return np.array(values, dtype=np.int64)


def _table(
    interpolation: pcc.tmm.InterpolationMethod = pcc.tmm.InterpolationMethod.LINEAR,
) -> pcc.tmm.LookupTable1D:
    x, y = np.array([0.0, 100.0, 1.0 / 3.0 * 1e4]), np.array([1.0, 0.1 + 0.2, 1.0])
    return pcc.tmm.LookupTable1D(x, y, interpolation, pcc.tmm.ExtrapolationMethod.PERIODIC)


def _model() -> pc.ThermalModel:
    """A model with something of every kind that the file keeps, from several makers."""
    model = pc.ThermalModel("sat")
    tmm = model.tmm
    gone = tmm.add_submodel("gone")
    panel = tmm.add_submodel("Panel")
    tmm.remove_submodel(gone)
    nodes = tmm.nodes
    # Not in the order of their numbers.
    nodes.add_nodes(
        _numbers(30, 10, 20),
        NodeType.DIFFUSIVE,
        T=np.array([300.0, 290.0 + 1.0 / 3.0, 310.0]),
        C=np.array([100.0, 200.0, 300.0]),
        a=np.array([0.5, 0.25, 0.1]),
        eps=np.array([0.8, 0.7, 0.6]),
        source=Origin.CONDUCTION_BUILDER,
    )
    nodes.add_nodes(
        _numbers(10, 11),
        NodeType.DIFFUSIVE,
        T=np.array([280.0, 285.0]),
        C=np.array([50.0, 60.0]),
        submodel=panel,
        source=Origin.ESATAN_TMM_READER,
    )
    nodes.add_nodes(_numbers(99, 98), NodeType.BOUNDARY, T=np.array([3.0, 250.0]))
    nodes.set_values(Attribute.QS, _numbers(10), np.array([4.0]), source=Origin.ORBITAL_LOADS)
    # A load of zero that somebody gave.
    nodes.set_values(Attribute.QE, _numbers(10), np.array([0.0]), source=Origin.ORBITAL_LOADS)
    nodes.set_values(Attribute.C, _numbers(20), np.array([333.0]))
    nodes.set_values(Attribute.FY, _numbers(20), np.array([1.5]))

    tmm.conductive_couplings.add_couplings(
        _numbers(10, 20), _numbers(20, 30), np.array([0.1 + 0.2, 2.0]), source=MAKERS["conductive"]
    )
    tmm.conductive_couplings.add_couplings(
        _numbers(30, 10),
        _numbers(10, 11),
        np.array([1.0, 0.0]),
        submodel_1=0,
        submodel_2=np.array([0, panel], dtype=np.uint16),
    )
    # A boundary node with a diffusive one and with the other boundary one.
    tmm.conductive_couplings.add_couplings(
        _numbers(10), _numbers(98), np.array([0.2]), source=MAKERS["conductive"]
    )
    tmm.conductive_couplings.add_couplings(_numbers(98), _numbers(99), np.array([0.3]))
    tmm.radiative_couplings.add_couplings(
        _numbers(10, 20, 30, 11),
        _numbers(99, 99, 99, 99),
        np.array([0.01, 0.02, 0.03, 0.04]),
        submodel_1=np.array([0, 0, 0, panel], dtype=np.uint16),
        submodel_2=0,
        source=MAKERS["radiative"],
    )

    parameters = tmm.parameters
    parameters.add_parameter("Power", 2.0 / 3.0)
    parameters.add_parameter("count", 3)
    parameters.add_parameter("on", True)
    parameters.add_parameter("text", 'a "word"\nand ñ')
    parameters.add_parameter("matrix", np.array([[1.0, 2.0], [np.nan, 1.0 / 3.0]]))
    parameters.add_parameter("whole", np.array([[1, 2, 3]], dtype=np.int32))
    parameters.add_parameter("flags", np.array([[True], [False]]))
    parameters.add_parameter("empty", np.zeros((0, 3)))
    parameters.add_parameter("no_limit", np.inf)
    # The name of the second comes before that of the table it is evaluated at.
    parameters.add_table("wave", _table(), "time")
    parameters.add_generated_table(
        Origin.ORBITAL_LOADS, "after", _table(pcc.tmm.InterpolationMethod.STEP), "WAVE"
    )
    formulas = tmm.formulas
    formulas.add_formula("QI30", "Power * (0.1 + sin(time / 1000)) * after")
    formulas.add_formula("GL(20, 30)", "2 + 0.001 * T20")
    formulas.add_formula("QI:Panel:11", "QI30 / 3")
    formulas.add_generated_formulas(
        Origin.ORBITAL_LOADS,
        [pcc.parameters.GeneratedFormula(tmm.entity("QA20"), "5 * wave(time / 2)")],
    )
    formulas.parameters_with_derivatives.add_parameter("Power")

    _add_heaters(tmm)
    tmm.time = 12.5
    tmm.callback_transient_time_change()
    tmm.stefan_boltzmann = 5.67e-8
    return model


def _add_heaters(tmm: pcc.tmm.ThermalMathematicalModel) -> None:
    heater = pcc.tmm.ThermostatHeater()
    heater.power, heater.on_temperature, heater.off_temperature = 20.0, 295.0, 296.0
    heater.steady_mode = pcc.tmm.SteadyMode.PROPORTIONAL
    heater.steady_set_point = 295.5
    wired = heater.nodes
    wired.sensors, wired.loads, wired.factors = [10], [10, 20], [0.25, 0.75]
    wired.load = pcc.tmm.HeaterLoad.QR
    heater.nodes = wired
    tmm.heaters.define("battery", heater)
    pid = pcc.tmm.PidHeater()
    pid.set_point, pid.proportional_gain, pid.integral_gain = 305.0, 1.5, 0.01
    wired = pid.nodes
    wired.sensors, wired.loads = [30], [30]
    wired.load = pcc.tmm.HeaterLoad.QR
    pid.nodes = wired
    tmm.heaters.define("Optics", pid)


def _saved(model: pc.ThermalModel, tmp_path: Path) -> pc.ThermalModel:
    assert sc.Scenario().save(tmp_path / "case.json", model) == ()
    return sc.load_model(tmp_path / "case.json")


def _model_with_a_flow() -> pc.ThermalModel:
    """The same without its submodel, since the core solves no model with both."""
    model = _model()
    model.tmm.formulas.remove_formula("QI:panel:11")
    panel = model.tmm.submodel_id("panel")
    assert panel is not None
    model.tmm.remove_submodel(panel)
    model.tmm.one_way_couplings.add_couplings(_numbers(20), _numbers(10), np.array([0.7]))
    return model


def _solved(model: pc.ThermalModel, *, steady: bool) -> Any:
    solvers: Any = model.solvers
    if steady:
        solver = solvers.steady.steady_state
    else:
        solver = solvers.transient.crank_nicolson
        solver.set_simulation_time(0.0, 4000.0, 10.0, 500.0)
    solver.initialize()
    solver.solve()
    solver.deinitialize()
    return np.asarray(model.tmm.nodes.get_values(Attribute.T)).copy()


def test_everything_comes_back(tmp_path: Path) -> None:
    model = _model()
    loaded = _saved(model, tmp_path)
    ours, theirs = model.tmm, loaded.tmm

    assert (theirs.name, theirs.time, theirs.stefan_boltzmann) == ("sat", 12.5, 5.67e-8)
    # The core keeps the names of submodels in lower case.
    names = [[tmm.submodel_name(s) for s in tmm.submodel_ids()][1:] for tmm in (ours, theirs)]
    assert names == [["panel"], ["panel"]]
    assert theirs.nodes.num_diff_nodes == 5
    assert theirs.nodes.num_bound_nodes == 2
    assert _labels(theirs) == _labels(ours) == [10, 20, 30, "panel:10", "panel:11", 98, 99]
    for attribute in Attribute.__members__.values():
        np.testing.assert_array_equal(
            theirs.nodes.get_values(attribute), ours.nodes.get_values(attribute)
        )
        quantity = pcc.tmm.quantity_of(attribute)
        for i in range(7):
            maker = theirs.nodes.sources().origin(quantity, i)
            assert maker == ours.nodes.sources().origin(quantity, i), (attribute, i)
    for i in range(7):
        one, other = (tmm.nodes.sources().owners(i) for tmm in (ours, theirs))
        assert (one.user, one.file, one.geometry) == (other.user, other.file, other.geometry)

    for name, maker in MAKERS.items():
        one, other = (getattr(tmm, f"{name}_couplings") for tmm in (ours, theirs))
        assert _couplings(theirs, other) == _couplings(ours, one)
        assert other.source(10, 20 if name == "conductive" else 99) == maker
    makers = [theirs.conductive_couplings.source(*ends) for ends in ((30, 10), (10, 98), (98, 99))]
    assert makers == [Origin.USER, MAKERS["conductive"], Origin.USER]


def test_one_way_couplings_come_back(tmp_path: Path) -> None:
    couplings = _saved(_model_with_a_flow(), tmp_path).tmm.one_way_couplings
    assert couplings.num_couplings == 1
    assert couplings.get_coupling_value(20, 10) == 0.7


def _labels(tmm: Any) -> list[int | str]:
    numbers, submodels = keys.split_arrays(np.asarray(tmm.nodes.node_keys()))
    pairs = zip(numbers.tolist(), submodels.tolist(), strict=True)
    return [f"{tmm.submodel_name(s)}:{n}" if s else n for n, s in pairs]


def _couplings(tmm: Any, couplings: Any) -> list[tuple[Any, ...]]:
    first, second, values = keys.coupling_keys(couplings)
    ends = [[keys.label(tmm, k) for k in end.tolist()] for end in (first, second)]
    return [*zip(*ends, values.tolist(), strict=True)]


def test_parameters_tables_formulas_and_heaters_come_back(tmp_path: Path) -> None:
    model = _model()
    loaded = _saved(model, tmp_path)
    ours, theirs = model.tmm, loaded.tmm

    given = theirs.parameters.data
    assert given.keys() == ours.parameters.data.keys()
    for name, value in ours.parameters.data.items():
        assert type(given[name]) is type(value), name
        np.testing.assert_array_equal(given[name], value, strict=isinstance(value, np.ndarray))
    assert theirs.parameters.table_names() == ours.parameters.table_names()
    for name in ("wave", "after"):
        one, other = ours.parameters.table(name), theirs.parameters.table(name)
        assert other.evaluated_at == one.evaluated_at
        assert other.origin == one.origin
        for field in ("x", "y"):
            np.testing.assert_array_equal(
                getattr(other.lookup_table, field), getattr(one.lookup_table, field)
            )
        for field in ("interpolation_method", "extrapolation_method"):
            assert getattr(other.lookup_table, field) == getattr(one.lookup_table, field)

    listed: list[Any] = [tmm.formulas.formulas for tmm in (ours, theirs)]
    formulas = [
        [(f.entity.string_representation(), f.expression, f.origin) for f in each]
        for each in listed
    ]
    assert formulas[1] == formulas[0]
    assert len(formulas[1]) == 4
    assert theirs.formulas.parameters_with_derivatives.parameter_names == ["Power"]

    assert theirs.heaters.names == ours.heaters.names
    heaters: Any = theirs.heaters
    battery, optics = heaters.thermostat("battery"), heaters.pid("Optics")
    assert (battery.power, battery.on_temperature, battery.off_temperature) == (20.0, 295.0, 296.0)
    assert battery.steady_set_point == 295.5
    assert battery.nodes.load == pcc.tmm.HeaterLoad.QR
    assert (battery.nodes.sensors, battery.nodes.loads) == ([10], [10, 20])
    assert battery.nodes.factors == [0.25, 0.75]
    assert (optics.set_point, optics.proportional_gain, optics.integral_gain) == (305.0, 1.5, 0.01)
    assert optics.max_power == np.inf


@pytest.mark.parametrize("steady", [True, False])
@pytest.mark.parametrize("make", [_model, _model_with_a_flow])
def test_the_model_read_gives_the_same_temperatures(
    tmp_path: Path, make: Callable[[], pc.ThermalModel], *, steady: bool
) -> None:
    model = make()
    loaded = _saved(model, tmp_path)
    np.testing.assert_array_equal(
        _solved(loaded, steady=steady), _solved(model, steady=steady), strict=True
    )


def test_a_solved_model_saves_the_same_again(tmp_path: Path) -> None:
    model = _model()
    _solved(model, steady=False)
    loaded = _saved(model, tmp_path)
    # What the formulas and the heaters wrote is there, and is still of nobody.
    assert loaded.tmm.nodes.get_qr(20) == model.tmm.nodes.get_qr(20)
    assert loaded.tmm.nodes.get_qi(30) != 0.0
    assert loaded.tmm.nodes.source(30, Attribute.QI) == Origin.NONE
    first = (tmp_path / "case.json").read_bytes()
    _saved(loaded, tmp_path)
    assert (tmp_path / "case.json").read_bytes() == first


@pytest.mark.parametrize("which", ["formulas", "heaters"])
def test_switched_off_stays_off(tmp_path: Path, which: str) -> None:
    model = _model()
    getattr(model.tmm, which).active = False
    loaded = _saved(model, tmp_path)
    assert not getattr(loaded.tmm, which).active
    np.testing.assert_array_equal(_solved(loaded, steady=False), _solved(model, steady=False))


def test_the_time_that_the_formulas_read(tmp_path: Path) -> None:
    loaded = _saved(_model(), tmp_path).tmm
    loaded.formulas.add_formula("QS30", "2 * time")
    loaded.formulas.apply_formulas()
    assert loaded.nodes.get_qs(30) == 25.0


def test_an_empty_model(tmp_path: Path) -> None:
    loaded = _saved(pc.ThermalModel("nothing"), tmp_path)
    assert loaded.tmm.name == "nothing"
    assert loaded.tmm.nodes.num_nodes == 0


def test_a_mathematical_model_alone(tmp_path: Path) -> None:
    model = _model()
    sc.Scenario().save(tmp_path / "whole.json", model)
    sc.Scenario().save(tmp_path / "alone.json", model.tmm)
    whole, alone = (
        json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))["model"]
        for name in ("whole", "alone")
    )
    assert whole.pop("geometry")["children"] == []
    assert alone == whole
    assert sc.load_model(tmp_path / "alone.json").gmm.name == "sat"


def test_both_names(tmp_path: Path) -> None:
    model = _model()
    model.tmm.name = "network"
    loaded = _saved(model, tmp_path)
    assert (loaded.name, loaded.tmm.name) == ("sat", "network")


@pytest.mark.parametrize(
    ("temperature", "initially_on", "mode", "said"),
    [
        (None, True, "ON_OFF", False),
        (290.0, True, "ON_OFF", False),
        (290.0, False, "ON_OFF", True),
        (290.0, False, "PROPORTIONAL", False),
        (299.0, True, "ON_OFF", True),
    ],
)
def test_a_heater_that_was_left_on_or_off(
    tmp_path: Path, temperature: float | None, mode: str, *, initially_on: bool, said: bool
) -> None:
    tmm = _model().tmm
    heater: Any = tmm.heaters.thermostat("battery")
    heater.initially_on = initially_on
    heater.transient_mode = pcc.tmm.TransientMode[mode]
    tmm.heaters.define("battery", heater)
    if temperature is not None:
        tmm.nodes.set_values(Attribute.T, _numbers(10), np.array([temperature]))
        tmm.heaters.update(tmm)
    now, then = ("off", "on") if initially_on else ("on", "off")
    message = f"that the heater battery is {now}: a transient will start with it {then}"
    assert sc.Scenario().save(tmp_path / "case.json", tmm) == ((message,) if said else ())


def test_whoever_made_a_value_can_write_it_again(tmp_path: Path) -> None:
    loaded = _saved(_model(), tmp_path).tmm
    ten, new = _numbers(10), np.array([7.0])
    loaded.nodes.set_values(Attribute.QS, ten, new, source=Origin.ORBITAL_LOADS)
    assert loaded.nodes.get_qs(10) == 7.0
    # A capacity that the user gave is kept from the generators.
    loaded.nodes.set_values(Attribute.C, _numbers(20), new, source=Origin.CONDUCTION_BUILDER)
    assert loaded.nodes.get_C(20) == 333.0


def _scenario() -> sc.Scenario:
    return sc.Scenario(
        name="hot",
        period=1000.0,
        heaters=[sc.Heater("unit", sensors=[30], loads=[30])],
        modes=[
            sc.OperatingMode(
                "on", {20: 30.0}, heaters={"unit": sc.Thermostat(5.0, on=300.0, off=302.0)}
            ),
            sc.OperatingMode("off", {20: 1.0}),
        ],
        start="on",
        changes=[sc.ModeChange("off", time=400.0)],
    )


def test_a_scenario_with_its_model(tmp_path: Path) -> None:
    path = tmp_path / "case.json"
    model, scenario = _model(), _scenario()
    scenario.write(model)
    scenario.save(path, model)
    again, loaded = sc.Scenario.load(path), sc.load_model(path)
    assert (again.name, again.changes) == ("hot", scenario.changes)
    # It knows its own things in the model read, and writes them again.
    written = again.write(loaded)
    assert written.replaced == ()
    assert loaded.tmm.parameters.table_names() == model.tmm.parameters.table_names()
    assert loaded.tmm.heaters.names == model.tmm.heaters.names
    np.testing.assert_array_equal(_solved(loaded, steady=False), _solved(model, steady=False))
    sc.remove_modes(loaded)
    assert loaded.tmm.parameters.table_names() == ["after", "wave"]


def _with_function(model: pc.ThermalModel) -> None:
    model.tmm.formulas.add_callable_formula("QS30", lambda: 1.0)


def _with_general_formula(model: pc.ThermalModel) -> None:
    model.tmm.formulas.add_general_formula("QS30", update=lambda _: 1.0)


def _with_callback(model: pc.ThermalModel) -> None:
    model.callbacks.time_change = lambda *_: None


def _with_callback_of_the_tmm(model: pc.ThermalModel) -> None:
    model.tmm.python_extern_callback_transient_after_timestep = lambda *_: None


def _with_a_derivative_of_nothing(model: pc.ThermalModel) -> None:
    model.tmm.parameters.add_parameter("gone", 1.0)
    model.tmm.formulas.parameters_with_derivatives.add_parameter("gone")
    model.tmm.parameters.remove_parameter("gone")


def _with_data(model: pc.ThermalModel) -> None:
    table = pcc.tmm.LookupTableVec1D(np.array([0.0, 1.0]), np.ones((2, 1)))
    model.tmm.thermal_data.tables.add_table("measured", table)


def _with_a_flow_and_a_submodel(model: pc.ThermalModel) -> None:
    model.tmm.one_way_couplings.add_coupling(20, 10, 0.7)


@pytest.mark.parametrize(
    ("add", "named"),
    [
        (_with_function, "the formula of QS30, a Python function"),
        (_with_general_formula, "the formula of QS30, a Python function"),
        (_with_callback, "the callback time_change"),
        (_with_callback_of_the_tmm, "the callback transient_after_timestep of the tmm"),
        (_with_a_derivative_of_nothing, "the derivatives with respect to gone"),
        (_with_data, "the table measured of thermal_data"),
        (_with_a_flow_and_a_submodel, "the one-way couplings, which nothing lists"),
    ],
)
def test_what_the_file_cannot_keep_is_said(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    add: Callable[[pc.ThermalModel], None],
    named: str,
) -> None:
    model = _model()
    add(model)
    path = tmp_path / "case.json"
    with caplog.at_level(logging.WARNING, logger="pycanha"):
        (said,) = sc.Scenario().save(path, model)
        assert said.startswith(named)
        pc.log.flush()
        assert caplog.text.count(named) == 1
        loaded = sc.load_model(path)
        pc.log.flush()
        assert caplog.text.count(named) == 2
    assert len(loaded.tmm.formulas.formulas) == 4


@pytest.mark.parametrize(
    ("target", "formula", "message"),
    [
        ("GR(10, 20)", "1.0", r"until its formulas are right(.|\n)*GR"),
        ("QS30", np.inf, "QS30 could not be added again as inf"),
    ],
)
def test_a_formula_that_could_not_be_added_again(
    tmp_path: Path, target: str, formula: float | str, message: str
) -> None:
    path = tmp_path / "case.json"
    path.write_text("before")
    model = _model()
    model.tmm.formulas.add_formula(target, formula)
    with pytest.raises(ValueError, match=message):
        sc.Scenario().save(path, model)
    assert path.read_text() == "before"


def test_a_parameter_with_another_name(tmp_path: Path) -> None:
    """The formula goes on with it, and is saved with the name it has now."""
    model = _model()
    parameters = model.tmm.parameters
    parameters.rename_parameter("Power", "hot_power")
    # Another one with the name it had.
    parameters.add_parameter("Power", 50.0)
    sc.Scenario().save(tmp_path / "case.json", model)
    loaded = sc.load_model(tmp_path / "case.json").tmm
    formulas: Any = loaded.formulas.formulas
    texts = {f.entity.string_representation(): f.expression for f in formulas}
    assert "hot_power" in texts["QI30"]
    assert loaded.formulas.parameters_with_derivatives.parameter_names == ["hot_power"]
    before = loaded.nodes.get_qi(30)
    for tmm in (model.tmm, loaded):
        tmm.parameters.set_parameter("hot_power", 4.0)
        tmm.formulas.apply_formulas()
    assert loaded.nodes.get_qi(30) == model.tmm.nodes.get_qi(30) != before


def test_a_model_that_could_not_be_read(tmp_path: Path) -> None:
    """Here the node is another one, with a load of the user, and the formula still runs."""
    model = _model()
    nodes = model.tmm.nodes
    nodes.remove_node(20)
    nodes.add_nodes(_numbers(20), NodeType.DIFFUSIVE, qa=np.array([1.0]))
    model.tmm.conductive_couplings.add_coupling(20, 30, 1.0)
    with pytest.raises(ValueError, match="could not be read back: the formula of QA20 is of"):
        sc.Scenario().save(tmp_path / "case.json", model)
    assert not list(tmp_path.iterdir())


def test_an_emissivity_given_during_a_solve(tmp_path: Path) -> None:
    model = _model()
    callbacks: Any = model.callbacks
    callbacks.after_timestep = lambda _: model.tmm.nodes.set_eps(99, 0.3)
    _solved(model, steady=False)
    assert model.tmm.nodes.source(99, Attribute.EPS) == Origin.NONE
    sc.Scenario().save(tmp_path / "case.json", model)
    loaded = sc.load_model(tmp_path / "case.json").tmm
    assert loaded.nodes.get_eps(99) == 0.3
    assert loaded.nodes.source(99, Attribute.EPS) == Origin.USER


def test_values_that_are_not_finite(tmp_path: Path) -> None:
    model = _model()
    model.tmm.nodes.set_values(Attribute.C, _numbers(20, 30), np.array([np.nan, np.inf]))
    model.tmm.formulas.add_formula("QS30", "0 / 0")
    loaded = _saved(model, tmp_path)
    assert np.isnan(loaded.tmm.nodes.get_C(20))
    assert loaded.tmm.nodes.get_C(30) == np.inf


def test_couplings_as_a_formula_left_them(tmp_path: Path) -> None:
    """Below zero or not a number, which nobody but a formula may write."""
    left = {"GL(20,30)": -1.5, "GL(10,panel:11)": np.nan, "GR(10,99)": np.inf}
    model = _model()
    model.tmm.formulas.remove_formula("GL(20,30)")
    for target, value in left.items():
        model.tmm.formulas.add_formula(target, value)
    model.tmm.formulas.apply_formulas()
    for target in left:
        model.tmm.formulas.remove_formula(target)
    loaded = _saved(model, tmp_path).tmm
    for target, value in left.items():
        np.testing.assert_equal(loaded.entity(target).get_value(), value)
    assert loaded.conductive_couplings.source(20, 30) == Origin.CONDUCTION_BUILDER
    assert len(loaded.formulas.formulas) == 3

    flowing = _model_with_a_flow()
    flowing.tmm.formulas.add_formula("GF(20,10)", -2.5)
    flowing.tmm.formulas.apply_formulas()
    loaded = _saved(flowing, tmp_path).tmm
    assert loaded.one_way_couplings.get_coupling_value(20, 10) == -2.5


def test_the_file_can_be_read_by_a_person(tmp_path: Path) -> None:
    path = tmp_path / "case.json"
    sc.Scenario(name="hot").save(path, _model())
    lines = [line.strip().rstrip(",") for line in path.read_text(encoding="utf-8").splitlines()]
    assert '[10, 20, 0.30000000000000004, "CONDUCTION_BUILDER"]' in lines
    assert '[10, "panel:11", 0.0]' in lines
    assert '["QI:panel:11", "QI30 / 3"]' in lines


def test_a_save_that_fails_leaves_the_file_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "case.json"
    sc.Scenario().save(path, _model())
    before = path.read_bytes()

    def fails(self: Path, *_: object, **__: object) -> None:
        with self.open("w") as file:
            file.write("{")
        raise OSError

    monkeypatch.setattr(type(path), "write_text", fails)
    with pytest.raises(OSError):  # noqa: PT011
        sc.Scenario().save(path, _model())
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_a_file_without_model(tmp_path: Path) -> None:
    _scenario().save(tmp_path / "case.json")
    with pytest.raises(ValueError, match="has no thermal model"):
        sc.load_model(tmp_path / "case.json")


def _change(path: Path, change: Callable[[dict[str, Any]], object]) -> None:
    saved = json.loads(path.read_text(encoding="utf-8"))
    change(saved["model"])
    path.write_text(json.dumps(saved), encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m.pop("nodes"), "cannot be read: KeyError"),
        (
            lambda m: m["conductive"].append([10, 77, 1.0]),
            "are conductive couplings given twice, or",
        ),
        (lambda m: m["radiative"].append([10, 99, 1.0]), "are radiative couplings given twice, or"),
        (lambda m: m["one_way"].append([10, 77, 1.0]), "are one-way couplings given twice, or"),
        (lambda m: m["conductive"].append(["Box:1", 10, 1.0]), "Box:1 is of no"),
        (lambda m: m["nodes"]["rows"].append(m["nodes"]["rows"][0]), "are nodes given twice"),
        (lambda m: m["heaters"][0].update(type="Oven"), "cannot be read: KeyError"),
        (lambda m: m["nodes"]["rows"][0].__setitem__(0, 10**30), "cannot be read: OverflowError"),
        (lambda m: m["parameters"].update(POWER=1.0), "POWER is given twice"),
        (lambda m: m["parameters"].update(T5=1.0), "no parameter T5"),
        (lambda m: m["parameters"].update(k={"flaot": "3"}), "cannot be read: KeyError: 'array'"),
        (lambda m: m["tables"].append(m["tables"][0]), "table after is given twice"),
        (lambda m: m["heaters"].append(m["heaters"][0]), "heater battery is given twice"),
        (lambda m: m["tables"][1].update(evaluated_at="after"), "evaluated at one another"),
        (lambda m: m["formulas"].append(["QS30", "1 +"]), "could not parse"),
        (
            lambda m: m["formulas"].append(["QA20", "1.0", "ORBITAL_LOADS"]),
            "formula of QA20 is of ORBITAL_LOADS",
        ),
    ],
)
def test_a_file_changed_by_hand(
    tmp_path: Path, change: Callable[[dict[str, Any]], object], message: str
) -> None:
    path = tmp_path / "case.json"
    sc.Scenario().save(path, _model())
    _change(path, change)
    with pytest.raises(ValueError, match=message):
        sc.load_model(path)
