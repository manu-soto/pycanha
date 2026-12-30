"""Uncertainty of a steady state against the closed-form chain of tests.uq.models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from pycanha_core.tmm import LookupTable1D

import pycanha as pc
import pycanha.tmm as pm
from pycanha import uq
from pycanha.solvers.steady import SteadyState

from .. import submodels
from .models import (
    G2B,
    G12,
    ONE_THREAD,
    QA,
    QB,
    add_submodel_twin,
    chain,
    chain_temperatures,
    radiating_chain,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

HAS_CORE_JACOBIAN = hasattr(SteadyState, "jacobian")


def steady(
    model: pc.ThermalModel,
    params: Sequence[uq.UncertainParameter],
    outputs: Sequence[int | str] | None = None,
) -> uq.SteadyStudy:
    return uq.SteadyStudy(model, params, outputs, settings=ONE_THREAD)


# d(T1, T2) / d(qa, qb, g12, g2b) of the chain at its nominal values.
JACOBIAN = np.array(
    [
        [1.0 / G12 + 1.0 / G2B, 1.0 / G2B, -QA / G12**2, -(QA + QB) / G2B**2],
        [1.0 / G2B, 1.0 / G2B, 0.0, -(QA + QB) / G2B**2],
    ]
)


def ten_percent(*names: str, group: str | None = None) -> list[uq.UncertainParameter]:
    return [uq.UncertainParameter(n, 0.10, relative=True, group=group) for n in names]


def test_nominal_and_outputs() -> None:
    study = steady(chain(), ten_percent("qa"))
    assert study.outputs == (1, 2)
    assert study.kmos == (uq.Kmo("T", 1), uq.Kmo("T", 2))
    sens = study.sensitivity()
    np.testing.assert_allclose(sens.nominal, chain_temperatures(), atol=1e-8)


@pytest.mark.parametrize("derivatives", ["auto", "finite-difference"])
def test_derivative_sensitivity_is_the_jacobian_times_the_range(derivatives: str) -> None:
    names = ("qa", "qb", "g12", "g2b")
    nominal = np.array([QA, QB, G12, G2B])
    study = steady(chain(), ten_percent(*names))
    sens = study.sensitivity(derivatives=derivatives)  # type: ignore[arg-type]
    assert sens.items == names
    assert sens.method == "derivative"
    expected = (JACOBIAN * (0.1 * nominal)).T  # rows: items
    np.testing.assert_allclose(sens.plus, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(sens.minus, -expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(sens.plus_values, 1.1 * nominal)
    np.testing.assert_allclose(sens.minus_values, 0.9 * nominal)
    if derivatives == "finite-difference" or not HAS_CORE_JACOBIAN:
        assert set(sens.derivative_sources.values()) == {"finite-difference"}
    else:
        assert set(sens.derivative_sources.values()) == {"core"}


def test_direct_sensitivity_is_exact() -> None:
    study = steady(chain(), ten_percent("g12", "qa"))
    sens = study.sensitivity("direct")
    t1, t2 = chain_temperatures()
    up = chain_temperatures(g12=1.1 * G12)
    down = chain_temperatures(g12=0.9 * G12)
    np.testing.assert_allclose(sens.plus[0], [up[0] - t1, up[1] - t2], atol=1e-8)
    np.testing.assert_allclose(sens.minus[0], [down[0] - t1, down[1] - t2], atol=1e-8)
    assert sens.derivative_sources == {}


def test_classical_equation_6_1() -> None:
    params = [
        *ten_percent("qa", "g12"),
        uq.UncertainParameter("g2b", 0.10, relative=True, nature="systematic"),
    ]
    result = steady(chain(), params).classical("direct")
    t1 = chain_temperatures()[0]
    rise_qa = chain_temperatures(qa=1.1 * QA)[0] - t1
    rise_g12 = chain_temperatures(g12=0.9 * G12)[0] - t1
    fall_g12 = t1 - chain_temperatures(g12=1.1 * G12)[0]
    rise_g2b = chain_temperatures(g2b=0.9 * G2B)[0] - t1
    fall_g2b = t1 - chain_temperatures(g2b=1.1 * G2B)[0]
    # Statistical items in quadrature, the systematic one added (node 1, column 0).
    assert result.upper[0] == pytest.approx(np.hypot(rise_qa, rise_g12) + rise_g2b, abs=1e-8)
    assert result.lower[0] == pytest.approx(np.hypot(rise_qa, fall_g12) + fall_g2b, abs=1e-8)
    assert result.symmetric[0] == pytest.approx(
        np.hypot(rise_qa, max(rise_g12, fall_g12)) + max(rise_g2b, fall_g2b), abs=1e-8
    )
    shares = result.shares()
    assert shares[:, 0].sum() == pytest.approx(1.0)
    assert shares[2, 0] == 0.0  # systematic
    assert "eq 6-1" in result.summary()


def test_group_is_one_item_varied_together() -> None:
    params = ten_percent("qa", "qb", group="loads")
    sens = steady(chain(), params).sensitivity("direct")
    assert sens.items == ("loads",)
    t1, t2 = chain_temperatures()
    both = chain_temperatures(qa=1.1 * QA, qb=1.1 * QB)
    np.testing.assert_allclose(sens.plus[0], [both[0] - t1, both[1] - t2], atol=1e-8)


def test_reciprocal_range_on_a_conductance() -> None:
    # +/- 50 % on the contact resistance is -33 % / +100 % on the conductance.
    params = [uq.ecss.uncertain("g12", "contact_by_similarity", reciprocal=True)]
    sens = steady(chain(), params).sensitivity("direct")
    assert sens.minus_values[0] == pytest.approx(G12 / 0.5)
    assert sens.plus_values[0] == pytest.approx(G12 / 1.5)
    # A larger resistance (t = +1) is a smaller conductance: node 1 warms.
    assert sens.plus[0, 0] == pytest.approx(chain_temperatures(g12=G12 / 1.5)[0] - 269.0)


def test_linearity_finds_the_nonlinear_parameter() -> None:
    lin = steady(chain(), ten_percent("qa", "g12")).linearity()
    worst = dict(zip(lin.derivative.items, lin.max_error(), strict=True))
    assert worst["qa"] < 1e-6  # T is linear in a load
    # T1 goes with 1 / g12: second-order error of the first-order change at +/- 10 %.
    exact = chain_temperatures(g12=0.9 * G12)[0] - chain_temperatures()[0]
    assert worst["g12"] == pytest.approx(exact - QA / G12**2 * 0.1 * G12, rel=1e-4)
    assert lin.nonlinear(1e-3) == ("g12",)


def test_monte_carlo_linear_matches_the_analytic_spread() -> None:
    study = steady(chain(), ten_percent("qa", "g12"))
    mc = study.monte_carlo(20_000, seed=7)
    assert mc.samples.shape == (20_000, 2)
    assert mc.count == 20_000
    assert mc.failed == 0
    # Normal law, the range read as 2 sigma.
    sigma = np.hypot(JACOBIAN[0, 0] * 0.05 * QA, JACOBIAN[0, 2] * 0.05 * G12)
    assert mc.std[0] == pytest.approx(sigma, rel=0.01)
    assert mc.mean[0] == pytest.approx(mc.nominal[0], abs=0.01)
    rise, fall = mc.uncertainty(0.95)
    assert rise[0] == pytest.approx(1.6449 * sigma, rel=0.02)
    assert fall[0] == pytest.approx(1.6449 * sigma, rel=0.02)
    lo, hi = mc.percentile_interval(95.0)
    assert lo[0] <= mc.percentile(95.0)[0] <= hi[0]
    assert mc.probability_above(mc.nominal)[0] == pytest.approx(0.5, abs=0.02)
    assert mc.probability_below(np.inf)[0] == 1.0
    assert "draws" in mc.summary()


def test_too_few_draws_leave_an_end_of_the_percentile_interval_open() -> None:
    def interval(count: int, q: float) -> tuple[float, float]:
        # Draws 1, 2, ... count: the value of a draw is its rank.
        ranks = np.arange(1.0, count + 1.0)[:, None]
        mc = uq.MonteCarlo(
            kmos=(uq.Kmo("T", 1),),
            nominal=np.zeros(1),
            samples=ranks,
            parameters=("qa",),
            values=ranks,
            evaluator="linear",
            sampling="random",
            seed=None,
        )
        lo, hi = mc.percentile_interval(q)
        return float(lo[0]), float(hi[0])

    # All the draws lie below the 95th percentile with a chance of 0.95 ** n: more than the
    # 2.5 % left over that end with 71 draws, less with 72.
    assert interval(72, 95.0)[1] == 72.0
    assert interval(71, 95.0)[1] == np.inf
    # The other end is the 17th of 20: P(B < 17) = 1.6 % and P(B <= 17) = 7.5 %.
    assert interval(20, 95.0) == (17.0, np.inf)
    assert interval(20, 5.0) == (-np.inf, 4.0)


def test_monte_carlo_is_reproducible_and_check_measures_the_surrogate() -> None:
    study = steady(chain(), ten_percent("qa", "g12"))
    a = study.monte_carlo(200, seed=3, check=20)
    b = study.monte_carlo(200, seed=3)
    np.testing.assert_array_equal(a.samples, b.samples)
    assert a.check is not None
    assert a.check.samples.size == 20
    worst = a.check.max_error()
    # The only non-linearity is 1/g12 on node 1: small, not zero.
    assert 0.0 < worst[0] < 0.2
    assert worst[1] < 1e-6


def test_monte_carlo_direct_agrees_with_linear_for_small_ranges() -> None:
    params = [uq.UncertainParameter("qa", 0.01, relative=True), *ten_percent("qb")]
    study = steady(chain(), params, outputs=[1])
    lin = study.monte_carlo(64, seed=11)
    direct = study.monte_carlo(64, seed=11, evaluator="direct")
    np.testing.assert_array_equal(lin.values, direct.values)
    np.testing.assert_allclose(lin.samples, direct.samples, atol=1e-6)


def test_grouped_draws_move_together() -> None:
    params = [
        uq.UncertainParameter("qa", 0.1, relative=True, group="loads"),
        uq.UncertainParameter("qb", 0.3, relative=True, distribution="uniform", group="loads"),
    ]
    mc = steady(chain(), params).monte_carlo(500, seed=1)
    ranks = np.argsort(np.argsort(mc.values, axis=0), axis=0)
    np.testing.assert_array_equal(ranks[:, 0], ranks[:, 1])


def test_bounds_hold_in_every_draw() -> None:
    params = [uq.UncertainParameter("g12", 1.9, lower=0.5, upper=3.0)]
    mc = steady(chain(), params).monte_carlo(2000, seed=5, sampling="random")
    assert mc.values.min() >= 0.5
    assert mc.values.max() <= 3.0


def test_the_model_is_left_as_it_was() -> None:
    model = chain()
    tmm = model.tmm
    model.parameters.add_parameter("unused", 1.0)
    tmm.formulas.parameters_with_derivatives.add_parameter("qb")
    before_t = tmm.nodes.get_values(pc.tmm.NodeAttribute.T).copy()
    study = steady(model, ten_percent("qa", "g12"))
    study.monte_carlo(50, seed=1, check=3)
    study.sensitivity("direct")
    study.linearity()
    np.testing.assert_array_equal(tmm.nodes.get_values(pc.tmm.NodeAttribute.T), before_t)
    assert model.parameters.get_parameter("qa") == QA
    assert model.parameters.get_parameter("g12") == G12
    assert list(tmm.formulas.parameters_with_derivatives.parameter_names) == ["qb"]


def test_parameter_read_by_no_formula_falls_back_and_moves_nothing() -> None:
    model = chain()
    model.parameters.add_parameter("unused", 1.0)
    sens = steady(model, ten_percent("qa", "unused")).sensitivity()
    assert sens.derivative_sources["unused"] == "finite-difference"
    np.testing.assert_allclose(sens.plus[1], 0.0, atol=1e-9)
    np.testing.assert_allclose(sens.plus[0], 0.1 * QA * JACOBIAN[:, 0], atol=1e-6)


def test_parameter_of_a_table_that_a_formula_reads_too_falls_back() -> None:
    """The core only sees the formula: it takes the value of the table as a constant."""
    model = chain()
    points = np.array([0.0, 100.0])
    model.parameters.add_table("of_qa", LookupTable1D(points, 3.0 * points), "qa")
    model.tmm.formulas.remove_formula("QI2")
    model.tmm.formulas.add_formula("QI2", "of_qa")
    model.tmm.formulas.apply_formulas()
    sens = steady(model, ten_percent("qa", "g2b")).sensitivity()
    assert sens.derivative_sources == {"qa": "finite-difference", "g2b": "core"}
    # Node 2 gets 3 qa, and passes on the qa of node 1 too.
    np.testing.assert_allclose(
        sens.plus[0], 0.1 * QA * np.array([4.0 / G2B + 1.0 / G12, 4.0 / G2B])
    )
    with pytest.raises(RuntimeError, match="no derivative for"):
        steady(model, ten_percent("qa")).sensitivity(derivatives="core")


def _chain_with_code(how: str) -> pc.ThermalModel:
    """The chain, whose node 2 takes qa too, from Python code."""
    model = chain()
    tmm, params = model.tmm, model.parameters
    tmm.formulas.remove_formula("QI2")

    def heat(*_: object) -> float:
        qa = params.get_parameter("qa")
        assert isinstance(qa, float)
        return QB + qa

    if how == "general formula":
        tmm.formulas.add_general_formula("QI2", update=heat)
    elif how == "callable formula":
        tmm.formulas.add_callable_formula("QI2", heat)
    else:
        model.callbacks.solver_loop = lambda ctx: ctx.tmm.nodes.set_qi(2, heat())
        model.callbacks.active = how == "callback"
    tmm.formulas.apply_formulas()
    return model


@pytest.mark.parametrize("how", ["general formula", "callable formula", "callback"])
def test_what_python_code_does_with_a_parameter_is_in_its_derivative(how: str) -> None:
    """The core sees the formula of node 1 alone, and gave dT1/dqa = 1.5 for 2.5."""
    study = steady(_chain_with_code(how), ten_percent("qa"))
    sens = study.sensitivity()
    assert sens.derivative_sources == {"qa": "finite-difference"}
    np.testing.assert_allclose(sens.plus[0], 0.1 * QA * np.array([2.5, 2.0]), atol=1e-5)
    with pytest.raises(RuntimeError, match="written in Python"):
        study.sensitivity(derivatives="core")


@pytest.mark.skipif(not HAS_CORE_JACOBIAN, reason="this pycanha-core has no SteadyState.jacobian")
def test_callbacks_that_do_not_run_leave_the_derivatives_to_the_core() -> None:
    sens = steady(_chain_with_code("idle callback"), ten_percent("qa")).sensitivity()
    assert sens.derivative_sources == {"qa": "core"}


@pytest.mark.skipif(HAS_CORE_JACOBIAN, reason="this pycanha-core derives steady states")
def test_core_only_needs_the_core_jacobian() -> None:
    study = steady(chain(), ten_percent("qa"))
    with pytest.raises(RuntimeError, match="jacobian"):
        study.sensitivity(derivatives="core")


@pytest.mark.skipif(not HAS_CORE_JACOBIAN, reason="this pycanha-core has no SteadyState.jacobian")
def test_core_jacobian_matches_finite_differences_with_radiation() -> None:
    names = ("qa", "g12", "gr19")
    params = [uq.UncertainParameter(n, 0.05, relative=True) for n in names]
    tight = pc.solvers.Settings(tolerance=1e-10, threads=1)
    study = uq.SteadyStudy(radiating_chain(), params, settings=tight)
    core = study.sensitivity(derivatives="core")
    assert set(core.derivative_sources.values()) == {"core"}
    fd = study.sensitivity(derivatives="finite-difference", fd_step=0.05)
    np.testing.assert_allclose(core.plus, fd.plus, rtol=1e-4, atol=1e-6)
    unused_model = chain()
    unused_model.parameters.add_parameter("unused", 1.0)
    with pytest.raises(RuntimeError, match="unused"):
        steady(unused_model, ten_percent("unused")).sensitivity(derivatives="core")


def test_inputs_are_checked() -> None:
    model = chain()
    with pytest.raises(ValueError, match="not in the model"):
        steady(model, ten_percent("nope"))
    with pytest.raises(ValueError, match="boundary"):
        steady(model, ten_percent("qa"), outputs=[9])
    with pytest.raises(ValueError, match="not in the model"):
        steady(model, ten_percent("qa"), outputs=[42])
    with pytest.raises(ValueError, match="at least one"):
        steady(model, [])
    study = steady(model, ten_percent("qa"))
    with pytest.raises(ValueError, match="method"):
        study.sensitivity("guess")
    with pytest.raises(ValueError, match="evaluator"):
        study.monte_carlo(10, evaluator="guess")
    with pytest.raises(ValueError, match="sampling"):
        study.monte_carlo(10, sampling="guess")
    with pytest.raises(ValueError, match="derivatives"):
        study.sensitivity(derivatives="guess")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fd_step"):
        study.linearity(fd_step=0.0)


# ------------------------------------------------------- nodes of a submodel, same numbers


def test_outputs_of_a_submodel_go_by_name() -> None:
    model = add_submodel_twin(chain())
    everything = steady(model, ten_percent("qa"))
    assert everything.outputs == (1, 2, "unit:1", "unit:2")
    study = steady(model, ten_percent("qa"), ["UNIT:2", 2])
    assert study.outputs == ("unit:2", 2)
    assert study.kmos == (uq.Kmo("T", "unit:2"), uq.Kmo("T", 2))
    with pytest.raises(ValueError, match="node unit:9 is a boundary node"):
        steady(model, ten_percent("qa"), ["unit:9"])
    for unknown in ("unit:3", "wing:1", 3):
        with pytest.raises(ValueError, match=f"node {unknown} is not in the model"):
            steady(model, ten_percent("qa"), [unknown])


@pytest.mark.parametrize("derivatives", ["auto", "finite-difference"])
def test_the_same_number_in_a_submodel_is_another_output(derivatives: str) -> None:
    names = ("qa", "qb", "g12", "g2b")
    study = steady(add_submodel_twin(chain()), ten_percent(*names), ["unit:2", 1, "unit:1", 2])
    sens = study.sensitivity(derivatives=derivatives)  # type: ignore[arg-type]
    own, twin = chain_temperatures(), chain_temperatures(2.0 * QA, 2.0 * QB)
    np.testing.assert_allclose(sens.nominal, [twin[1], own[0], twin[0], own[1]], atol=1e-7)
    # Twice the loads: every derivative of the twin is twice the one of the chain.
    expected = JACOBIAN * (0.1 * np.array([QA, QB, G12, G2B]))
    rows = np.array([2.0 * expected[1], expected[0], 2.0 * expected[0], expected[1]])
    np.testing.assert_allclose(sens.plus, rows.T, rtol=1e-5, atol=1e-6)
    assert sens.index("T", "unit:1") == 2
    assert "T[unit:1]" in study.classical().summary()


def test_the_state_of_every_submodel_is_put_back() -> None:
    model = add_submodel_twin(chain())
    before = submodels.temperatures(model)
    steady(model, ten_percent("qa"), [1]).sensitivity("direct")
    assert submodels.temperatures(model) == before


def controller(sensors: list[int], loads: list[int]) -> pm.PidHeater:
    heater = pm.PidHeater()
    heater.nodes.sensors, heater.nodes.loads = sensors, loads
    heater.set_point = 320.0
    heater.proportional_gain = heater.integral_gain = 0.2
    return heater


def test_controllers_that_depend_on_each_other_use_finite_differences() -> None:
    # Three controllers and two temperatures: one of the three equations
    # follows from the others, and the core refuses the system.
    model = chain()
    for number, neighbour in ((3, 1), (4, 2)):
        heated = pm.Node(number)
        heated.T = 300.0
        model.tmm.add_node(heated)
        model.tmm.add_conductive_coupling(neighbour, number, 1.0)
        model.tmm.add_conductive_coupling(number, 9, 1.0)
    heaters = model.tmm.heaters
    heaters.define("three", controller([3], [3]))
    heaters.define("four", controller([4], [4]))
    heaters.define("both", controller([3, 4], [3]))
    settings = pc.solvers.Settings(threads=1, tolerance=1e-10, max_iterations=5000)
    study = uq.SteadyStudy(model, ten_percent("qa", "qb"), settings=settings)
    first, direct = study.sensitivity(), study.sensitivity("direct")
    assert set(first.derivative_sources.values()) == {"finite-difference"}
    np.testing.assert_allclose(first.plus, direct.plus, atol=1e-6)
    with pytest.raises(RuntimeError, match="holds a temperature"):
        study.sensitivity(derivatives="core")


def test_the_first_order_follows_a_proportional_heater() -> None:
    model = chain()
    # The heater warms node 1 through a node whose load no formula gives.
    heated = pm.Node(3)
    heated.T = 300.0
    model.tmm.add_node(heated)
    model.tmm.add_conductive_coupling(1, 3, 1.0)
    model.tmm.add_conductive_coupling(3, 9, 1.0)
    heater = pm.ThermostatHeater()
    heater.nodes.sensors = heater.nodes.loads = [3]
    heater.on_temperature, heater.off_temperature, heater.power = 250.0, 290.0, 10.0
    heater.steady_mode = pm.SteadyMode.PROPORTIONAL
    model.tmm.heaters.define("heater", heater)
    settings = pc.solvers.Settings(threads=1, tolerance=1e-10, max_iterations=1000)
    study = uq.SteadyStudy(model, ten_percent("qa", "qb"), settings=settings)
    first, direct = study.sensitivity(), study.sensitivity("direct")
    assert set(first.derivative_sources.values()) == {"core"}
    # Linear between the thresholds, so the first order is exact.
    np.testing.assert_allclose(first.plus, direct.plus, atol=1e-7)
    np.testing.assert_allclose(first.minus, direct.minus, atol=1e-7)
