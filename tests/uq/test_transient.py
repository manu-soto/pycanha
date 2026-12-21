"""Uncertainty of a transient against the closed-form RC network of tests.uq.models."""

from __future__ import annotations

import math

import numpy as np
import pytest

import pycanha as pc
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
