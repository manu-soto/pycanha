"""Fits of made-up tests: the answer is the one the readings were made with."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from pycanha_core.parameters import Origin
from pycanha_core.tmm import LookupTable1D

import pycanha as pc
import pycanha.tmm as pm
from pycanha import correlation as co
from pycanha.correlation import _runs

from ..uq.models import (
    ONE_THREAD,
    TB,
    C,
    G,
    Q,
    add_submodel_twin,
    chain,
    chain_temperatures,
    radiating_chain,
    rc,
    rc_temperature,
)
from .models import (
    SENSORS,
    chain_cases,
    chain_parameters,
    correlation,
    hidden_node,
    warm_up,
)

if TYPE_CHECKING:
    from pycanha.correlation._runs import Derivatives


@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("derivatives", ["core", "finite-difference"])
def test_steady_test_without_noise(log: bool, derivatives: Derivatives) -> None:
    test = correlation(
        chain(), chain_parameters(log=log), chain_cases(3.1, 0.7), derivatives=derivatives
    )
    result = test.fit()
    assert result.converged
    assert result.values == pytest.approx({"g12": 3.1, "g2b": 0.7}, rel=1e-6)
    assert result.before.errors().rms > 1.0
    assert result.after.errors().rms < 1e-5
    assert {p.derivatives for p in result.parameters} == {derivatives}
    assert result.identifiability.determined == ("g12", "g2b")


def test_node_numbers_of_numpy() -> None:
    sensors = [co.Sensor(s, n, 0.1) for s, n in zip("AB", np.array([1, 2]), strict=True)]
    result = correlation(chain(), chain_parameters(), chain_cases(3.1, 0.7), sensors).fit()
    assert result.values == pytest.approx({"g12": 3.1, "g2b": 0.7}, rel=1e-6)


def test_a_parameter_that_nothing_sees_does_not_slow_the_fit() -> None:
    model = chain()
    model.parameters.add_parameter("spare", 1.0)
    alone = correlation(model, chain_parameters(), chain_cases(3.1, 0.7)).fit()
    parameters = [*chain_parameters(), co.FitParameter("spare", 0.0, 2.0)]
    result = correlation(model, parameters, chain_cases(3.1, 0.7)).fit()
    assert result.values == pytest.approx({"g12": 3.1, "g2b": 0.7, "spare": 1.0}, rel=1e-6)
    assert result.identifiability.unseen == ("spare",)
    assert result.evaluations == alone.evaluations < 12


def test_radiation() -> None:
    def temperatures(g12: float, g2b: float, gr: float, load: float) -> dict[str, float]:
        model = radiating_chain()
        for name, value in (("g12", g12), ("g2b", g2b), ("gr19", gr), ("qa", load)):
            model.parameters.set_parameter(name, value)
        model.tmm.formulas.apply_formulas()
        solver = model.solvers.steady.steady_state
        solver.tolerance, solver.threads, solver.max_iterations = 1e-9, 1, 50
        solver.initialize()
        solver.solve()
        return {"A": model.tmm.nodes.get_T(1), "B": model.tmm.nodes.get_T(2)}

    truth = {"g12": 2.7, "g2b": 1.4, "gr19": 0.05}
    cases = [
        co.SteadyCase(f"{q} W", temperatures(2.7, 1.4, 0.05, q), parameters={"qa": q})
        for q in (2.0, 60.0)
    ]
    parameters = [*chain_parameters(), co.FitParameter("gr19", 0.0, 0.2)]
    result = correlation(radiating_chain(), parameters, cases).fit()
    assert result.values == pytest.approx(truth, rel=1e-5)


def test_loads_and_boundaries_given_by_node() -> None:
    """A model without formulas for the loads and the sink: the case gives them by node."""
    model = chain()
    for entity in ("QI1", "QI2"):
        assert model.tmm.formulas.remove_formula(entity)
    t1, t2 = chain_temperatures(20.0, 6.0, 3.1, 0.7)
    cases = [
        co.SteadyCase(
            "warm sink",
            {"A": t1 + 30.0, "B": t2 + 30.0},
            temperatures={9: TB + 30.0},
            heat={1: 20.0, 2: 6.0},
        )
    ]
    result = correlation(model, chain_parameters(), cases).fit()
    assert result.values == pytest.approx({"g12": 3.1, "g2b": 0.7}, rel=1e-6)
    assert model.tmm.nodes.get_qi(1) == 10.0
    assert model.tmm.nodes.get_T(9) == TB


@pytest.mark.parametrize("derivatives", ["core", "finite-difference"])
def test_transient(derivatives: Derivatives) -> None:
    parameters = [co.FitParameter("q", 1.0, 30.0), co.FitParameter("c", 10.0, 200.0)]
    case = warm_up(np.arange(5.0, 101.0, 5.0), 14.0, G, 80.0)
    result = correlation(rc(), parameters, [case], SENSORS[:1], derivatives=derivatives).fit()
    assert result.values == pytest.approx({"q": 14.0, "c": 80.0}, rel=1e-4)


def test_steady_and_transient_together() -> None:
    """The warm-up alone gives q : g : c and not their size; a steady state adds nothing to
    it, and a second load does."""
    truth = {"g": 1.3, "c": 80.0}
    parameters = [co.FitParameter("g", 0.2, 5.0), co.FitParameter("c", 10.0, 200.0)]
    steady = co.SteadyCase("steady", {"A": TB + 25.0 / 1.3}, parameters={"q": 25.0})
    moving = warm_up(np.arange(5.0, 101.0, 5.0), Q, **truth)
    result = correlation(rc(), parameters, [steady, moving], SENSORS[:1]).fit()
    assert result.values == pytest.approx(truth, rel=1e-4)
    assert result.after.errors("steady").readings == 1
    assert result.after.errors("warm-up").readings == 20


def test_readings_between_outputs_and_gaps() -> None:
    times = np.array([0.0, 3.3, 7.1, 20.05, 61.0, 99.9])
    case = warm_up(times, 14.0, G, 80.0, step=0.25)
    readings = np.array(case.readings["A"], dtype=float)
    readings[2] = math.nan
    case = co.TransientCase("gaps", times, {"A": readings}, time_step=0.25)
    assert case.run_times == (0.0, 99.9, 0.25, 0.25)
    parameters = [co.FitParameter("q", 1.0, 30.0), co.FitParameter("c", 10.0, 200.0)]
    result = correlation(rc(), parameters, [case], SENSORS[:1]).fit()
    assert result.values == pytest.approx({"q": 14.0, "c": 80.0}, rel=1e-3)
    np.testing.assert_array_equal(result.after.time, np.delete(times, 2))


def test_the_outputs_follow_the_readings_when_they_are_even() -> None:
    def interval(times: list[float], step: float, **kwargs: Any) -> float:
        return co.TransientCase(
            "x", times, {"A": [300.0] * len(times)}, time_step=step, **kwargs
        ).run_times[3]

    assert interval([60.0, 120.0, 180.0], 10.0, start_time=0.0) == 60.0
    assert interval([60.0, 120.0, 180.0], 10.0, start_time=30.0) == 10.0
    assert interval([0.0, 60.0, 120.0], 7.0) == 7.0
    assert interval([0.0, 60.0, 120.0], 10.0, output_interval=20.0) == 20.0
    # A third of the time between readings, but for the digits left out.
    assert interval([100.0, 200.0, 300.0], 33.3333, start_time=0.0) == 3 * 33.3333
    assert interval([100.0, 200.0, 300.0], 33.0, start_time=0.0) == 33.0


def test_a_time_step_with_few_digits() -> None:
    """Its outputs are as close to the readings as those of the exact one."""
    times = np.arange(100.0, 1001.0, 100.0)
    model = rc()
    model.parameters.set_parameter("c", 400.0)
    calculated = [
        correlation(model, [co.FitParameter("q", 1.0, 30.0)], [case], SENSORS[:1])
        .compare()
        .calculated
        for case in (warm_up(times, Q, G, 400.0, step) for step in (100.0 / 3.0, 33.3333))
    ]
    np.testing.assert_allclose(calculated[1], calculated[0], atol=1e-3)


def test_start_temperatures_of_a_transient() -> None:
    times = np.arange(0.0, 101.0, 10.0)
    cooling = TB + 40.0 * np.exp(-times * 1.7 / C)
    case = co.TransientCase(
        "cool-down",
        times,
        {"A": cooling},
        time_step=0.5,
        temperatures={1: TB + 40.0},
        parameters={"q": 0.0},
    )
    result = correlation(rc(), [co.FitParameter("g", 0.2, 5.0)], [case], SENSORS[:1]).fit()
    assert result.values == pytest.approx({"g": 1.7}, rel=1e-4)


def test_sensor_between_nodes_and_in_a_submodel() -> None:
    model = add_submodel_twin(chain())
    t1, t2 = chain_temperatures(g12=3.1, g2b=0.7)
    twin1, _ = chain_temperatures(20.0, 8.0, 3.1, 0.7)
    sensors = [
        co.Sensor("between", {1: 1.0, 2: 3.0}, sigma=0.1),
        co.Sensor("twin", "unit:1", sigma=0.1),
    ]
    cases = [co.SteadyCase("only", {"between": 0.25 * t1 + 0.75 * t2, "twin": twin1})]
    result = correlation(model, chain_parameters(), cases, sensors).fit()
    assert result.values == pytest.approx({"g12": 3.1, "g2b": 0.7}, rel=1e-6)
    # The same node written in two ways.
    twice = co.Sensor("between", {1: 0.5, "1": 0.5, 2: 3.0}, sigma=0.1)
    result = correlation(model, chain_parameters(), cases, [twice, sensors[1]]).fit()
    assert result.values == pytest.approx({"g12": 3.1, "g2b": 0.7}, rel=1e-6)


# -- noise ------------------------------------------------------------------------


@pytest.mark.parametrize("bias", [0.0, 0.3])
def test_sigma_is_the_spread_of_the_answers_of_noisy_tests(bias: float) -> None:
    """The same test repeated with other noise: the error over ``sigma`` has a spread of 1."""
    rng = np.random.default_rng(20)
    sensors = [co.Sensor(s.name, s.node, s.sigma, bias) for s in SENSORS]
    model, off, misfit = chain(), [], []
    for _ in range(150):
        noise = 0.1 * rng.standard_normal((2, 2)) + bias * rng.standard_normal(2)
        result = correlation(model, chain_parameters(), chain_cases(3.1, 0.7, noise), sensors).fit()
        off.append(
            [(p.value - t) / p.sigma for p, t in zip(result.parameters, (3.1, 0.7), strict=True)]
        )
        misfit.append(result.misfit**2)
    spread = np.sqrt(np.mean(np.square(off), axis=0))
    np.testing.assert_allclose(spread, 1.0, atol=0.15)
    assert np.mean(misfit) == pytest.approx(1.0, abs=0.25)


def test_a_bias_does_not_average_out() -> None:
    """A thousand readings of one sensor say no more of a level than its calibration does."""
    case = warm_up(np.linspace(400.0, 1400.0, 1001), Q, G, C, step=1.0)
    parameter = [co.FitParameter("q", 1.0, 30.0)]
    known = {
        bias: correlation(rc(), parameter, [case], [co.Sensor("A", 1, 0.5, bias)])
        .identifiability()
        .sigma[0]
        for bias in (0.0, 0.5)
    }
    # T = TB + q / g once warm, and g is 1.
    assert known[0.0] == pytest.approx(0.5 / math.sqrt(1001), rel=1e-2)
    assert known[0.5] == pytest.approx(0.5, rel=1e-2)


# -- parameters the test does not determine ---------------------------------------


def test_parameter_the_sensors_do_not_see() -> None:
    """No steady state feels a capacity: the fit leaves it where it was, and says so."""
    model = rc()
    parameters = [co.FitParameter("g", 0.2, 5.0), co.FitParameter("c", 10.0, 200.0)]
    noisy = TB + Q / 1.6 + 0.07
    result = correlation(
        model, parameters, [co.SteadyCase("only", {"A": noisy})], SENSORS[:1]
    ).fit()
    assert result.values["g"] == pytest.approx(Q / (noisy - TB), rel=1e-6)
    assert result.values["c"] == pytest.approx(C, rel=1e-12)
    known = result.identifiability
    assert known.unseen == ("c",)
    assert known.determined == ("g",)
    assert known.entangled == ()
    assert known.range_left[1] == pytest.approx(1.0)
    assert "not seen by the sensors" in str(result)


def test_parameters_the_sensors_only_see_together() -> None:
    model = hidden_node()
    parameters = [
        co.FitParameter("ga", 0.5, 8.0),
        co.FitParameter("c", 10.0, 200.0),
        co.FitParameter("gb", 0.5, 8.0),
    ]
    cases = [co.SteadyCase("only", {"A": TB + 10.0 * (1.0 / 3.0 + 1.0 / 1.0)})]
    result = correlation(model, parameters, cases, SENSORS[:1]).fit()
    assert result.converged
    assert result.before.errors().rms > 3.0
    # The two in series are right, each of them need not be.
    a, b = result.values["ga"], result.values["gb"]
    assert 1.0 / a + 1.0 / b == pytest.approx(4.0 / 3.0, rel=1e-6)
    known = result.identifiability
    assert known.determined == ()
    assert known.unseen == ("c",)
    (pair,) = known.entangled
    assert pair.parameters == ("ga", "gb")
    # To first order, the example leaves the resistance in series as it is.
    change = pair.trade_off
    assert change["ga"] / a**2 == pytest.approx(-change["gb"] / b**2, rel=1e-2)
    assert "not told apart from gb" in str(result)
    # With one of them known, the other one is found.
    model.parameters.set_parameter("gb", 1.0)
    alone = correlation(model, parameters[:1], cases, SENSORS[:1]).fit()
    assert alone.values["ga"] == pytest.approx(3.0, rel=1e-6)
    assert alone.identifiability.determined == ("ga",)


@pytest.mark.parametrize("start", [(0.6, 7.0), (7.0, 1.0), (5.0, 0.6), (0.7, 0.7)])
def test_a_fit_ends_where_many_values_agree(start: tuple[float, float]) -> None:
    """Along the values that agree equally well nothing tells the fit where to stop, be the
    test exact or with readings that disagree among themselves."""
    model = hidden_node()
    for name, value in zip(("ga", "gb"), start, strict=True):
        model.parameters.set_parameter(name, value)
    parameters = [co.FitParameter("ga", 0.5, 8.0), co.FitParameter("gb", 0.5, 8.0)]
    for resistance, error in itertools.product((0.4, 1.0, 1.5), (0.0, 3.0)):
        cases = [
            co.SteadyCase(name, {"A": TB + 10.0 * resistance + off})
            for name, off in (("high", error), ("low", -error))
        ]
        result = correlation(model, parameters, cases, SENSORS[:1]).fit()
        assert result.converged
        assert result.evaluations < 20
        a, b = result.values["ga"], result.values["gb"]
        assert 1.0 / a + 1.0 / b == pytest.approx(resistance, rel=1e-5)


def test_a_parameter_nothing_sees_does_not_count_against_the_misfit() -> None:
    """Two readings, one sigma to each side of the model, and one parameter to fit them."""
    parameters = [co.FitParameter("g", 0.2, 5.0), co.FitParameter("c", 10.0, 200.0)]
    cases = [co.SteadyCase(f"{off} K", {"A": TB + Q / 1.6 + off}) for off in (-0.1, 0.1)]
    for chosen in (parameters, parameters[:1]):
        result = correlation(rc(), chosen, cases, SENSORS[:1]).fit()
        assert result.misfit == pytest.approx(math.sqrt(2.0), rel=1e-3)
    alone = correlation(rc(), parameters, cases[:1], SENSORS[:1]).fit()
    assert math.isnan(alone.misfit)


def test_what_a_test_would_tell_before_it_is_run() -> None:
    made_up = [co.SteadyCase("plan", {"A": 300.0})]
    parameters = [co.FitParameter("ga", 0.5, 8.0), co.FitParameter("gb", 0.5, 8.0)]
    one = correlation(hidden_node(), parameters, made_up, SENSORS[:1]).identifiability()
    assert one.determined == ()
    sensors = [SENSORS[0], co.Sensor("H", 3, sigma=0.1)]
    planned = [co.SteadyCase("plan", {"A": 300.0, "H": 300.0})]
    two = correlation(hidden_node(), parameters, planned, sensors).identifiability()
    assert two.determined == ("ga", "gb")


# -- bounds, misfit and failures --------------------------------------------------


@pytest.mark.parametrize(("truth", "bound"), [(6.0, "upper"), (0.5, "lower")])
def test_a_fit_stays_within_the_bounds(truth: float, bound: str) -> None:
    parameters = [co.FitParameter("g12", 1.0, 3.0), co.FitParameter("g2b", 0.2, 10.0)]
    result = correlation(chain(), parameters, chain_cases(truth, 0.7)).fit()
    g12, g2b = result.parameters
    assert (g12.at_bound, g2b.at_bound) == (bound, "")
    assert g12.lower <= g12.value <= g12.upper
    assert g12.value == pytest.approx({"upper": 3.0, "lower": 1.0}[bound], rel=1e-3)
    assert f"at its {bound} bound" in str(result)


def test_a_bound_that_stops_nobody() -> None:
    """A parameter that no reading sees stays at the bound where it was, one that they see is
    held there."""
    model = rc()
    model.parameters.set_parameter("c", 200.0)
    parameters = [co.FitParameter("g", G, 5.0), co.FitParameter("c", 10.0, 200.0)]
    cases = [co.SteadyCase("only", {"A": TB + Q / (0.5 * G)})]
    g, c = correlation(model, parameters, cases, SENSORS[:1]).fit().parameters
    assert (g.at_bound, c.at_bound) == ("lower", "")
    # Few readings of a poor sensor, but it is the bound that stops the parameter.
    poor = [co.Sensor("A", 1, 20.0)]
    model.parameters.set_parameter("g", 2.0)
    result = correlation(model, parameters[:1], cases, poor).fit()
    assert result.identifiability.determined == ()
    assert result.parameters[0].at_bound == "lower"


def test_differences_do_not_leave_the_bounds() -> None:
    """The start is a bound: a conductance of zero has no other side."""
    model = chain()
    model.parameters.set_parameter("g12", 1.0)
    model.tmm.formulas.apply_formulas()
    seen: list[Any] = []
    model.callbacks.solver_loop = lambda _: seen.append(model.parameters.get_parameter("g12"))
    parameters = [co.FitParameter("g12", 1.0, 3.0)]
    test = correlation(model, parameters, chain_cases(2.0, 1.0))
    # Node 1 is q / g12 above node 2, with 10 W and 3 W.
    slope = np.array([10.0, 3.0]) / 0.1
    exact = 1.0 / math.sqrt(np.sum(slope**2) + 3.0)
    assert test.identifiability().sigma[0] == pytest.approx(exact, rel=1e-2)
    assert test.fit().values == pytest.approx({"g12": 2.0}, rel=1e-4)
    assert min(seen) >= 1.0


def test_misfit_of_a_model_that_misses_something() -> None:
    off = [co.SteadyCase(c.name, {**c.readings}, c.parameters) for c in chain_cases(3.1, 0.7)]
    off[0].readings["B"] += 5.0  # type: ignore[index]
    result = correlation(chain(), chain_parameters(), off).fit()
    assert result.misfit > 5.0
    assert "do not cover" in str(result)
    good = correlation(chain(), chain_parameters(), chain_cases(3.1, 0.7)).fit()
    assert good.misfit < 1e-3
    assert "do not cover" not in str(good)


def test_a_step_the_model_does_not_solve_is_shortened(monkeypatch: pytest.MonkeyPatch) -> None:
    refused = []
    solve = _runs.Runs.solve

    def picky(self: Any, values: Any, *, derive: bool) -> Any:
        if values["g12"] < 3.0:
            refused.append(values["g12"])
            return None
        return solve(self, values, derive=derive)

    monkeypatch.setattr(_runs.Runs, "solve", picky)
    model = chain()
    # The first step from here goes to 2.7.
    model.parameters.set_parameter("g12", 5.0)
    result = correlation(model, chain_parameters(log=True), chain_cases(3.1, 0.7)).fit()
    assert result.values == pytest.approx({"g12": 3.1, "g2b": 0.7}, rel=1e-5)
    assert refused
    model.parameters.set_parameter("g12", 2.0)
    with pytest.raises(RuntimeError, match=r"did not solve with \{'g12': 2\.0"):
        correlation(model, chain_parameters(), chain_cases(3.1, 0.7)).fit()


def test_stopped_before_it_converged() -> None:
    result = correlation(chain(), chain_parameters(), chain_cases(3.1, 0.7)).fit(max_evaluations=2)
    assert not result.converged
    assert result.evaluations == 2
    assert "STOPPED" in str(result)


def test_time_steps_that_do_not_converge_are_told() -> None:
    settings = pc.solvers.Settings(ONE_THREAD)
    settings.max_iterations = 1
    parameters = [co.FitParameter("q", 1.0, 30.0)]
    case = warm_up(np.arange(5.0, 101.0, 5.0), 14.0, G, C)
    test = correlation(rc(), parameters, [case], SENSORS[:1], settings=settings)
    assert "warm-up: some time steps did not converge" in str(test.fit())
    settled = correlation(rc(), parameters, [case], SENSORS[:1]).fit()
    assert settled.warnings == ()


# -- derivatives ------------------------------------------------------------------


def test_both_ways_to_the_derivatives_agree() -> None:
    """Loads, both kinds of coupling and a capacity, in steady states and transients with
    readings missing and between outputs, through a sensor with a bias."""
    model = radiating_chain()
    tmm = model.tmm
    model.parameters.add_parameter("c", 30.0)
    tmm.formulas.add_formula("C1", "c")
    tmm.nodes.set_C(2, 20.0)
    tmm.formulas.apply_formulas()
    parameters = [
        co.FitParameter("qa", 5.0, 30.0),
        co.FitParameter("g12", 0.5, 8.0, log=True),
        co.FitParameter("g2b", 0.5, 8.0),
        co.FitParameter("gr19", 0.0, 0.1),
        co.FitParameter("c", 5.0, 100.0),
    ]
    sensors = [SENSORS[0], co.Sensor("M", {1: 0.3, 2: 0.7}, 0.2, bias=0.3)]
    times = np.array([0.0, 3.3, 7.1, 20.05, 61.0])
    readings = np.array([300.0, math.nan, 300.0, 300.0, 300.0])
    cases: list[co.SteadyCase | co.TransientCase] = [
        co.SteadyCase("steady", {"A": 300.0, "M": 300.0}, parameters={"qb": 9.0}),
        co.TransientCase("x", times, {"M": readings}, 0.5, temperatures={1: 270.0, 9: 240.0}),
    ]
    settings = pc.solvers.Settings(ONE_THREAD)
    settings.tolerance = 1e-9
    core, differences = (
        correlation(
            model, parameters, cases, sensors, settings=settings, derivatives=way, fd_step=1e-4
        ).identifiability()
        for way in ("core", "finite-difference")
    )
    np.testing.assert_allclose(core.sigma, differences.sigma, rtol=1e-6)
    np.testing.assert_allclose(core.correlation, differences.correlation, atol=1e-6)
    assert not np.any(core.range_left > 0.999)


def test_a_table_published_as_a_parameter() -> None:
    """The core takes the value of the table as a constant: the half that it would derive of a
    parameter that is read both by a formula and by a table is not its derivative."""
    model = chain()
    points = np.array([0.0, 10.0])
    model.parameters.add_parameter("p", 2.0)
    model.parameters.add_table("of_p", LookupTable1D(points, 0.1 + 0.4 * points), "p")
    for coupling, formula in (("GL(1,2)", "0.5 * p"), ("GL(2,9)", "of_p")):
        model.tmm.formulas.remove_formula(coupling)
        model.tmm.formulas.add_formula(coupling, formula)
    model.tmm.formulas.apply_formulas()
    parameters = [co.FitParameter("P", 0.2, 9.0)]
    cases = chain_cases(0.5 * 4.0, 0.1 + 0.4 * 4.0)
    result = correlation(model, parameters, cases).fit()
    assert result.values == pytest.approx({"P": 4.0}, rel=1e-6)
    assert result.parameters[0].derivatives == "finite-difference"
    # T2 = TB + (qa + qb) / g2b and T1 = T2 + qa / g12, over 0.1 K.
    slopes = [
        [14.0 * 0.4 / 1.7**2 + 10.0 * 0.5 / 4.0, 14.0 * 0.4 / 1.7**2],
        [11.0 * 0.4 / 1.7**2 + 3.0 * 0.5 / 4.0, 11.0 * 0.4 / 1.7**2],
    ]
    exact = 1.0 / math.sqrt(np.sum(np.square(slopes)) / 0.01)
    assert result.parameters[0].sigma == pytest.approx(exact, rel=1e-3)
    with pytest.raises(RuntimeError, match="no derivative for"):
        correlation(model, parameters, cases, derivatives="core").fit()


def test_names_of_parameters_in_capitals() -> None:
    parameters = [co.FitParameter("G12", 0.2, 10.0), co.FitParameter("g2b", 0.2, 10.0)]
    result = correlation(chain(), parameters, chain_cases(3.1, 0.7), derivatives="core").fit()
    assert result.values == pytest.approx({"G12": 3.1, "g2b": 0.7}, rel=1e-6)


def test_what_the_core_does_not_derive_goes_by_differences() -> None:
    model = chain()
    model.tmm.formulas.remove_formula("GL(1,2)")
    model.tmm.formulas.add_formula("GL(1,2)", "max(g12, 0.1)")
    result = correlation(model, chain_parameters(), chain_cases(3.1, 0.7)).fit()
    assert result.values == pytest.approx({"g12": 3.1, "g2b": 0.7}, rel=1e-5)
    assert [p.derivatives for p in result.parameters] == ["finite-difference", "core"]
    assert "Derivatives by finite differences: g12." in str(result)
    with pytest.raises(RuntimeError, match="no derivative"):
        correlation(model, chain_parameters(), chain_cases(3.1, 0.7), derivatives="core").fit()


def test_formula_written_in_python() -> None:
    model = chain()
    model.tmm.formulas.remove_formula("GL(1,2)")
    model.tmm.formulas.add_callable_formula(
        "GL(1,2)", lambda: model.parameters.get_parameter("g12")
    )
    result = correlation(model, chain_parameters(), chain_cases(3.1, 0.7)).fit()
    assert result.values == pytest.approx({"g12": 3.1, "g2b": 0.7}, rel=1e-5)
    assert {p.derivatives for p in result.parameters} == {"finite-difference"}
    with pytest.raises(RuntimeError, match="written in Python"):
        correlation(model, chain_parameters(), chain_cases(3.1, 0.7), derivatives="core").fit()


# -- the model is left as it was --------------------------------------------------


def _held(model: pc.ThermalModel) -> dict[str, object]:
    tmm = model.tmm
    qi, temperature = pm.NodeAttribute.QI, pm.NodeAttribute.T
    nodes = [int(n) for n in tmm.nodes.node_numbers()]
    return {
        "T": [tmm.nodes.get_T(n) for n in nodes],
        "qi": [tmm.nodes.get_qi(n) for n in nodes],
        "makers": [tmm.nodes.source(n, a) for n in nodes for a in (qi, temperature)],
        "GL": tmm.conductive_couplings.to_arrays()[2].tolist(),
        "parameters": {p: model.parameters.get_parameter(p) for p in ("q", "g", "c")},
        "selected": list(tmm.formulas.parameters_with_derivatives.parameter_names),
        "results": sorted(tmm.thermal_data.models.model_names),
        "time": tmm.time,
    }


def test_the_model_is_left_as_it_was() -> None:
    model = rc()
    model.tmm.formulas.parameters_with_derivatives.add_parameter("q")
    model.tmm.nodes.set_T(1, 271.0)
    held = _held(model)
    parameters = [co.FitParameter("g", 0.2, 5.0), co.FitParameter("c", 10.0, 200.0)]
    steady = co.SteadyCase("steady", {"A": TB + 20.0}, parameters={"q": 25.0})
    moving = co.TransientCase(
        "moving", [0.0, 50.0], {"A": [TB, TB + 4.0]}, time_step=1.0, temperatures={1: TB, 9: TB}
    )
    test = correlation(model, parameters, [steady, moving], SENSORS[:1])
    result = test.fit()
    assert _held(model) == held
    test.compare()
    test.identifiability()
    assert _held(model) == held
    result.apply(model)
    assert model.parameters.get_parameter("g") == result.values["g"]
    assert model.tmm.conductive_couplings.get_coupling_value(1, 9) == result.values["g"]
    # The errors of the model as it is now are those the fit left.
    np.testing.assert_allclose(test.compare().error, result.after.error, atol=1e-6)


def test_whoever_gave_a_value_is_still_who_gave_it() -> None:
    model = rc()
    model.tmm.formulas.remove_formula("QI1")
    orbit, load = Origin.ORBITAL_LOADS, pm.NodeAttribute.QI
    model.tmm.nodes.set_values(load, np.array([1]), np.array([Q]), source=orbit)
    case = co.SteadyCase("only", {"A": TB + 12.0}, heat={1: 24.0})
    result = correlation(model, [co.FitParameter("g", 0.2, 5.0)], [case], SENSORS[:1]).fit()
    assert result.values == pytest.approx({"g": 2.0}, rel=1e-6)
    assert model.tmm.nodes.get_qi(1) == Q
    assert model.tmm.nodes.source(1, load) == orbit


def test_results_of_the_user_are_not_touched() -> None:
    """Not even those with a name that the runs of a fit would take."""
    model = rc()
    models = model.tmm.thermal_data.models
    used = next(_runs._COUNTER)
    taken = {f"correlation_{used + i}" for i in range(1, 4)}
    for name in taken:
        models.add_model(name, pm.DataModel([1]))
    case = warm_up(np.arange(5.0, 101.0, 5.0), 14.0, G, C)
    correlation(model, [co.FitParameter("q", 1.0, 30.0)], [case], SENSORS[:1]).fit()
    assert set(models.model_names) == taken


def test_the_model_is_left_as_it_was_by_a_fit_that_fails() -> None:
    model = rc()
    model.tmm.formulas.remove_formula("QI1")
    model.tmm.formulas.add_formula("QI1", "max(q, 0)")
    held = _held(model)
    parameters = [co.FitParameter("q", 1.0, 30.0)]
    cases = [warm_up([0.0, 50.0], Q, G, C)]
    with pytest.raises(RuntimeError, match="no derivative"):
        correlation(model, parameters, cases, SENSORS[:1], derivatives="core").fit()
    assert _held(model) == held


def test_a_model_that_only_solves_with_the_values_given() -> None:
    """That includes asking the core for the derivatives it has, here not that of g12."""
    known = []
    for held in (0.0, 1.0):
        model = chain()
        model.tmm.formulas.remove_formula("GL(1,2)")
        model.tmm.formulas.add_formula("GL(1,2)", "max(g12, 0.1)")
        model.parameters.set_parameter("g2b", held)
        test = correlation(model, chain_parameters(), chain_cases(3.1, 0.7))
        known.append(test.identifiability({"g2b": 1.0}))
    np.testing.assert_allclose(known[0].sigma, known[1].sigma, rtol=1e-6)


# -- comparison and report --------------------------------------------------------


def test_errors_of_the_model_as_it_is() -> None:
    test = correlation(chain(), chain_parameters(), chain_cases(2.0, 1.0))
    # The model already is the one the readings were made with.
    np.testing.assert_allclose(test.compare().error, 0.0, atol=1e-6)
    other = test.compare({"g12": 1.0})
    assert other.pairs() == [("hot", "A"), ("hot", "B"), ("cold", "A"), ("cold", "B")]
    # q / g12 across the coupling, with 10 W hot and 3 W cold.
    np.testing.assert_allclose(other.error, [5.0, 0.0, 1.5, 0.0], atol=1e-6)
    hot = other.errors("hot")
    assert (hot.readings, hot.worst) == (2, pytest.approx(5.0))
    assert hot.mean == pytest.approx(2.5)
    assert hot.std == pytest.approx(2.5)
    assert hot.rms == pytest.approx(math.sqrt(12.5))
    assert other.errors(sensor="A").mean == pytest.approx(3.25)
    assert other.errors("cold", "A").worst == pytest.approx(1.5)
    assert other.beyond(2.0) == [("hot", "A", pytest.approx(5.0))]
    assert "+5.00" in str(other)
    with pytest.raises(KeyError, match="no case or sensor 'lukewarm'"):
        other.errors("lukewarm")


# -- what is refused --------------------------------------------------------------


def test_what_a_correlation_refuses() -> None:
    cases = chain_cases(3.1, 0.7)

    def refuses(match: str, parameters: Any = None, given: Any = cases, **kwargs: Any) -> None:
        with pytest.raises(ValueError, match=match):
            correlation(chain(), parameters or chain_parameters(), given, **kwargs).fit()

    refuses("parameter 'nope' is not in the model", [co.FitParameter("nope", 0.0, 1.0)])
    refuses(r"'g12' is 2, outside \[3, 4\]", [co.FitParameter("g12", 3.0, 4.0)])
    refuses("a parameter is given more than once", chain_parameters() * 2)
    refuses("a case is given more than once", given=cases * 2)
    refuses("at least one case", given=[])
    refuses("node 5 is not in the model", sensors=[co.Sensor("A", 5, 0.1)])
    refuses("node 9 is a boundary node", sensors=[co.Sensor("A", 9, 0.1)])
    refuses(r"sensors that are not given: \['B'\]", sensors=SENSORS[:1])
    refuses("derivatives must be", derivatives="exact")
    refuses("fd_step", fd_step=0.0)

    def case(**kwargs: Any) -> list[co.SteadyCase]:
        return [co.SteadyCase("x", {"A": 300.0}, **kwargs)]

    refuses("parameter 'zz' is not in the model", given=case(parameters={"zz": 1.0}))
    refuses("'g12' is one of those to fit", given=case(parameters={"g12": 1.0}))
    refuses("'G12' is one of those to fit", given=case(parameters={"G12": 1.0}))
    refuses("more than once", [co.FitParameter("g12", 0.2, 9.0), co.FitParameter("G12", 0.2, 9.0)])
    refuses("a formula of the model writes QI1", given=case(heat={1: 5.0}))
    refuses("node 9 is a boundary node; heat does nothing", given=case(heat={9: 5.0}))
    refuses("node 2 is not a boundary node", given=case(temperatures={2: 260.0}))
    refuses("node 77 is not in the model", given=case(temperatures={77: 300.0}))
    twin = add_submodel_twin(chain())
    with pytest.raises(ValueError, match="writes QI:unit:2"):
        correlation(twin, chain_parameters(), case(heat={"unit:2": 1.0}))
    with pytest.raises(ValueError, match="not fitted"):
        correlation(chain(), chain_parameters(), cases).compare({"qa": 1.0})


def test_heat_that_a_heater_writes() -> None:
    model = rc()
    model.tmm.formulas.remove_formula("QI1")
    heater = pm.ThermostatHeater()
    heater.nodes.sensors, heater.nodes.loads = [1], [1]
    heater.on_temperature, heater.off_temperature, heater.power = 280.0, 290.0, 20.0
    model.tmm.heaters.define("H", heater)
    case = co.SteadyCase("only", {"A": 270.0}, heat={1: 5.0})
    parameters = [co.FitParameter("g", 0.2, 5.0)]
    with pytest.raises(ValueError, match="heater 'H' writes the heat of node 1"):
        correlation(model, parameters, [case], SENSORS[:1])
    model.tmm.heaters.active = False
    result = correlation(model, parameters, [case], SENSORS[:1]).fit()
    assert result.values == pytest.approx({"g": 0.25}, rel=1e-6)


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: co.FitParameter("", 0.0, 1.0), "name is empty"),
        (lambda: co.FitParameter("g", 1.0, 1.0), "lower must be below upper"),
        (lambda: co.FitParameter("g", 0.0, math.inf), "finite"),
        (lambda: co.FitParameter("g", 0.0, 1.0, log=True), "lower > 0"),
        (lambda: co.Sensor("", 1, 0.1), "name is empty"),
        (lambda: co.Sensor("A", 1, 0.0), "sigma"),
        (lambda: co.Sensor("A", 1, 0.1, -1.0), "bias"),
        (lambda: co.Sensor("A", {1: 0.0}, 0.1), "weights"),
        (lambda: co.Sensor("A", {}, 0.1), "weights"),
        (lambda: co.SteadyCase("", {"A": 300.0}), "needs a name"),
        (lambda: co.SteadyCase("x", {"A": math.nan}), "no reading"),
        (lambda: co.SteadyCase("x", {}), "no reading"),
        (lambda: co.SteadyCase("x", {"A": -12.0}), "kelvin"),
        (lambda: co.SteadyCase("x", {"A": 300.0}, heat={1: math.nan}), "not finite"),
        (lambda: co.TransientCase("x", [0, 1], {"A": [300.0]}, 1.0), "1 readings of 'A' at 2"),
        (lambda: co.TransientCase("x", [1, 0], {"A": [300.0] * 2}, 1.0), "increase"),
        (lambda: co.TransientCase("x", [0], {"A": [300.0]}, 1.0), "start_time"),
        (lambda: co.TransientCase("x", [0, 1], {"A": [300.0] * 2}, 0.0), "time_step"),
        (lambda: co.TransientCase("x", [[0]], {"A": [[300.0]]}, 1.0), "list of finite times"),
    ],
)
def test_what_the_data_refuse(make: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make()


def test_settings_of_the_user() -> None:
    """Those of a transient with steps of its own or kept factors do not stop the fit."""
    settings = pc.solvers.Settings(ONE_THREAD)
    settings.reuse_factors = True
    settings.time_step_mode = pc.solvers.TimeStepMode.ADAPTIVE
    parameters = [co.FitParameter("q", 1.0, 30.0)]
    case = warm_up(np.arange(5.0, 101.0, 5.0), 14.0, G, C)
    test = correlation(rc(), parameters, [case], SENSORS[:1], settings=settings)
    # In steps of the case, whatever the settings say.
    fixed = correlation(rc(), parameters, [case], SENSORS[:1]).compare()
    np.testing.assert_allclose(test.compare().calculated, fixed.calculated, atol=1e-9)
    assert test.fit().values == pytest.approx({"q": 14.0}, rel=1e-4)


def test_nodes_without_capacity() -> None:
    model = rc()
    node = pm.Node(5)
    node.T = TB
    model.tmm.add_node(node)
    model.tmm.add_conductive_coupling(1, 5, 2.0)
    model.tmm.add_conductive_coupling(5, 9, 2.0)
    times = np.arange(5.0, 101.0, 5.0)
    # Two of 2 W/K in series next to g: node 5 is halfway between node 1 and the sink.
    halfway = [TB + 0.5 * (rc_temperature(t, 14.0, 1.6 + 1.0, 80.0) - TB) for t in times]
    case = co.TransientCase("x", times, {"A": halfway}, time_step=0.5, start_time=0.0)
    parameters = [co.FitParameter("g", 0.2, 5.0), co.FitParameter("c", 10.0, 200.0)]
    model.parameters.set_parameter("q", 14.0)
    result = correlation(model, parameters, [case], [co.Sensor("A", 5, 0.1)]).fit()
    assert result.values == pytest.approx({"g": 1.6, "c": 80.0}, rel=1e-4)
