"""Uncertainty of a transient against the closed-form RC network of tests.uq.models."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

import pycanha as pc
import pycanha.tmm as pm
from pycanha import uq

from .models import END, ONE_THREAD, TB, C, G, Q, add_submodel_twin, rc, rc_temperature

TIMES = {"start_time": 0.0, "end_time": END, "time_step": 0.05, "output_interval": 10.0}
RUN = {**TIMES, "settings": ONE_THREAD}


def study(*params: uq.UncertainParameter, **kwargs: object) -> uq.TransientStudy:
    return uq.TransientStudy(rc(), list(params), **RUN, **kwargs)  # type: ignore[arg-type]


def derivatives_at(t: float) -> dict[str, float]:
    """d T1(t) / d(q, g, c) of the RC network."""
    e = math.exp(-G * t / C)
    return {
        "q": (1.0 - e) / G,
        "g": -Q / G**2 * (1.0 - e) + Q / G * (t / C) * e,
        "c": -Q / G * (G * t / C**2) * e,
    }


def test_outputs_are_the_extremes_over_the_window() -> None:
    s = study(uq.UncertainParameter("q", 0.1, relative=True))
    assert s.kmos == (uq.Kmo("T_max", 1), uq.Kmo("T_min", 1))
    sens = s.sensitivity("direct")
    # Node 1 warms from TB: its highest temperature is at the end, its lowest at
    # the first output time after the start.
    np.testing.assert_allclose(sens.nominal, [rc_temperature(END), rc_temperature(10.0)], atol=2e-3)


def test_window() -> None:
    s = study(uq.UncertainParameter("q", 0.1, relative=True), window=(50.0, 70.0))
    sens = s.sensitivity("direct")
    np.testing.assert_allclose(
        sens.nominal, [rc_temperature(70.0), rc_temperature(50.0)], atol=2e-3
    )
    with pytest.raises(ValueError, match="window"):
        study(uq.UncertainParameter("q", 0.1, relative=True), window=(5.0, 1.0))


@pytest.mark.parametrize("derivatives", ["auto", "finite-difference"])
def test_derivative_sensitivity_matches_the_closed_form(derivatives: str) -> None:
    params = [uq.UncertainParameter(n, 0.1, relative=True) for n in ("q", "g", "c")]
    sens = study(*params).sensitivity(derivatives=derivatives)  # type: ignore[arg-type]
    expected_sources = "core" if derivatives == "auto" else "finite-difference"
    assert set(sens.derivative_sources.values()) == {expected_sources}
    end = derivatives_at(END)
    first = derivatives_at(10.0)
    for j, (name, nominal) in enumerate((("q", Q), ("g", G), ("c", C))):
        step = 0.1 * nominal
        np.testing.assert_allclose(
            sens.plus[j], [end[name] * step, first[name] * step], rtol=2e-3, atol=2e-4
        )
        np.testing.assert_allclose(sens.minus[j], -sens.plus[j], atol=1e-9)


def test_direct_sensitivity_of_the_capacity() -> None:
    # A capacity moves a transient and nothing in a steady state.
    sens = study(uq.ecss.uncertain("c", "capacity_equipment")).sensitivity("direct")
    exact = rc_temperature(END, c=1.25 * C) - rc_temperature(END)
    assert sens.plus[0, 0] == pytest.approx(exact, rel=2e-3)


def test_classical_and_linearity() -> None:
    params = [uq.UncertainParameter(n, 0.1, relative=True) for n in ("q", "g")]
    s = study(*params)
    result = s.classical()
    rises = result.sensitivity.increase()[:, 0]
    assert result.upper[0] == pytest.approx(np.hypot(*rises))
    lin = s.linearity()
    worst = dict(zip(lin.derivative.items, lin.max_error(), strict=True))
    assert worst["q"] < 1e-6  # the network is linear in its load
    assert worst["g"] > 1e-3  # and not in its conductance


def test_monte_carlo_linear_against_direct() -> None:
    params = [uq.UncertainParameter(n, 0.05, relative=True) for n in ("q", "c")]
    s = study(*params)
    mc = s.monte_carlo(40, seed=2, check=40)
    assert mc.check is not None
    np.testing.assert_allclose(mc.check.linear, mc.check.direct, atol=0.01)
    direct = s.monte_carlo(40, seed=2, evaluator="direct")
    np.testing.assert_allclose(mc.samples, direct.samples, atol=0.01)
    rise, _ = mc.uncertainty(0.9)
    assert rise[0] > 0.0


def test_parameter_read_by_no_formula_falls_back() -> None:
    model = rc()
    model.parameters.add_parameter("unused", 2.0)
    params = [uq.UncertainParameter(n, 0.1, relative=True) for n in ("q", "unused")]
    sens = uq.TransientStudy(model, params, **RUN).sensitivity()  # type: ignore[arg-type]
    assert sens.derivative_sources == {"q": "core", "unused": "finite-difference"}
    np.testing.assert_allclose(sens.plus[1], 0.0, atol=1e-9)
    with pytest.raises(RuntimeError, match="unused"):
        uq.TransientStudy(model, params, **RUN).sensitivity(derivatives="core")  # type: ignore[arg-type]


def test_formula_the_core_does_not_derive_falls_back() -> None:
    model = rc()
    model.tmm.formulas.remove_formula("QI1")
    model.tmm.formulas.add_formula("QI1", "max(q, 1.0)")
    params = [uq.UncertainParameter(n, 0.1, relative=True) for n in ("q", "g")]
    study = uq.TransientStudy(model, params, **RUN)  # type: ignore[arg-type]
    sens = study.sensitivity()
    assert sens.derivative_sources == {"q": "finite-difference", "g": "core"}
    expected = derivatives_at(END)["q"] * 0.1 * Q
    np.testing.assert_allclose(sens.plus[0][0], expected, rtol=2e-3)
    with pytest.raises(RuntimeError, match="no derivative"):
        study.sensitivity(derivatives="core")


@pytest.mark.parametrize("callback", ["solver_loop", "time_change"])
def test_what_a_callback_does_with_a_parameter_is_in_its_derivative(callback: str) -> None:
    """The callback doubles the heat that the formula of node 1 takes from q."""
    model = rc()

    def heat(ctx: Any) -> None:
        ctx.tmm.nodes.set_qa(1, model.parameters.get_parameter("q"))

    setattr(model.callbacks, callback, heat)
    model.callbacks.active = True
    q = uq.UncertainParameter("q", 0.1, relative=True)
    sens = uq.TransientStudy(model, [q], **RUN).sensitivity()  # type: ignore[arg-type]
    assert sens.derivative_sources == {"q": "finite-difference"}
    expected = 2.0 * derivatives_at(END)["q"] * 0.1 * Q
    np.testing.assert_allclose(sens.plus[0][0], expected, rtol=2e-3)


def test_the_model_is_left_as_it_was() -> None:
    model = rc()
    tmm = model.tmm
    names_before = list(tmm.thermal_data.models.model_names)
    s = uq.TransientStudy(model, [uq.UncertainParameter("q", 0.1, relative=True)], **RUN)  # type: ignore[arg-type]
    s.monte_carlo(10, seed=1, check=2)
    s.sensitivity("direct")
    assert list(tmm.thermal_data.models.model_names) == names_before
    np.testing.assert_array_equal(tmm.nodes.get_values(pc.tmm.NodeAttribute.T), [TB, TB])
    assert model.parameters.get_parameter("q") == Q
    assert list(tmm.formulas.parameters_with_derivatives.parameter_names) == []


def test_times_are_checked() -> None:
    with pytest.raises(ValueError, match="end_time"):
        uq.TransientStudy(
            rc(),
            [uq.UncertainParameter("q", 0.1)],
            start_time=10.0,
            end_time=5.0,
            time_step=1.0,
            output_interval=1.0,
        )


def test_the_same_number_in_a_submodel_is_another_output() -> None:
    params = [uq.UncertainParameter(n, 0.1, relative=True) for n in ("q", "g", "c")]
    alone = study(*params).sensitivity()
    both = uq.TransientStudy(
        add_submodel_twin(rc()),
        params,
        ["unit:1", 1],
        **RUN,  # type: ignore[arg-type]
    ).sensitivity()
    assert set(both.derivative_sources.values()) == {"core"}
    own, twin = both.index("T_max", 1), both.index("T_max", "unit:1")
    np.testing.assert_allclose(both.nominal[own], alone.nominal[0], atol=1e-6)
    np.testing.assert_allclose(both.nominal[twin], rc_temperature(END, q=2.0 * Q), atol=5e-3)
    np.testing.assert_allclose(both.plus[:, own], alone.plus[:, 0], rtol=1e-5, atol=1e-8)
    # The load is twice as large and the network linear, so every change is too.
    np.testing.assert_allclose(both.plus[:, twin], 2.0 * alone.plus[:, 0], rtol=1e-4, atol=1e-8)


def thermostat_model(switch: str) -> pc.ThermalModel:
    """A node held between 293 and 300 K by a thermostat, with a parameter nothing reads.

    ``switch`` is where the thermostat remembers: a native "heater", the "load" a
    callback gives, or a "parameter" the callback sets.
    """
    model = pc.ThermalModel("uq_thermostat")
    tmm = model.tmm
    plate = pm.Node(5)
    plate.T, plate.capacity = 296.0, 100.0
    sink = pm.Node(9)
    sink.type, sink.T = pm.NodeType.BOUNDARY, 280.0
    tmm.add_node(plate)
    tmm.add_node(sink)
    tmm.add_conductive_coupling(5, 9, 1.0)
    model.parameters.add_parameter("unused", 3.0)
    if switch == "heater":
        heater = pm.ThermostatHeater()
        heater.nodes.sensors = heater.nodes.loads = [5]
        heater.on_temperature, heater.off_temperature, heater.power = 293.0, 300.0, 50.0
        tmm.heaters.define("heater", heater)
        return model

    def give(ctx: pc.solvers.CallbackContext, power: float) -> None:
        if switch == "load":
            ctx.tmm.nodes.set_qi(5, power)
        else:
            ctx.tmm.parameters.set_parameter("power", power)

    def thermostat(ctx: pc.solvers.CallbackContext) -> None:
        temperature = ctx.tmm.nodes.get_T(5)
        if temperature < 293.0:
            give(ctx, 50.0)
        elif temperature > 300.0:
            give(ctx, 0.0)

    if switch == "parameter":
        model.parameters.add_parameter("power", 0.0)
        tmm.formulas.add_formula("QI5", "power")

    model.callbacks.after_timestep = thermostat
    model.callbacks.active = True
    return model


@pytest.mark.parametrize("switch", ["heater", "load", "parameter"])
def test_every_run_starts_with_the_same_thermostat(switch: str) -> None:
    model = thermostat_model(switch)
    run = uq.TransientStudy(
        model,
        [uq.UncertainParameter("unused", 1.0)],
        start_time=0.0,
        end_time=30.0,
        time_step=1.0,
        output_interval=1.0,
        settings=ONE_THREAD,
    )
    # A parameter nothing reads changes nothing, by any route.
    for sensitivity in (
        run.sensitivity("direct"),
        run.sensitivity(derivatives="finite-difference"),
    ):
        np.testing.assert_array_equal(sensitivity.plus, 0.0)
        np.testing.assert_array_equal(sensitivity.minus, 0.0)
    draws = run.monte_carlo(4, evaluator="direct", seed=1)
    np.testing.assert_array_equal(draws.samples, np.tile(draws.nominal, (4, 1)))
    assert model.tmm.nodes.get_qi(5) == 0.0
    if switch == "heater":
        assert not model.tmm.heaters.status("heater").evaluated
    if switch == "parameter":
        assert model.parameters.get_parameter("power") == 0.0


def test_the_model_is_left_at_its_time_with_its_loads_and_couplings() -> None:
    model = pc.ThermalModel("uq_state")
    tmm = model.tmm
    plate, sink = pm.Node(1), pm.Node(9)
    plate.T, plate.capacity = TB, C
    sink.type, sink.T = pm.NodeType.BOUNDARY, TB
    tmm.add_node(plate)
    tmm.add_node(sink)
    tmm.add_conductive_coupling(1, 9, 1.0)
    model.parameters.add_parameter("k", 1.0)
    tmm.formulas.add_formula("GL(1,9)", "k * (1 + 0.01 * (T1 - 250))")
    tmm.add_time_variable("load", [0.0, END], [5.0, 25.0])
    tmm.formulas.add_formula("QI1", "load")
    tmm.formulas.apply_formulas()

    def state() -> tuple[float, ...]:
        return (
            tmm.time,
            float(model.parameters.get_parameter("time")),
            tmm.nodes.get_T(1),
            tmm.nodes.get_qi(1),
            tmm.conductive_couplings.get_coupling_value(1, 9),
        )

    found = state()
    steady = uq.SteadyStudy(model, [uq.UncertainParameter("k", 0.1)], settings=ONE_THREAD)
    nominal = steady.sensitivity().nominal
    assert state() == found
    uq.TransientStudy(model, [uq.UncertainParameter("k", 0.1)], **RUN).sensitivity()  # type: ignore[arg-type]
    assert state() == found
    np.testing.assert_array_equal(steady.sensitivity().nominal, nominal)
