"""Ranges, laws and items of uncertain parameters."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from pycanha import uq
from pycanha.uq.parameters import items_of


def test_absolute_relative_and_asymmetric_ranges() -> None:
    assert uq.UncertainParameter("a", 0.03).at(0.8).ends() == pytest.approx((0.77, 0.83))
    assert uq.UncertainParameter("a", 0.1, relative=True).at(20.0).ends() == pytest.approx(
        (18.0, 22.0)
    )
    assert uq.UncertainParameter("a", 0.75, minus=0.5, relative=True).at(
        2.0
    ).ends() == pytest.approx((1.0, 3.5))
    assert uq.UncertainParameter("a", 0.1).below == pytest.approx(0.1)


def test_reciprocal_range() -> None:
    rng = uq.UncertainParameter("g", 0.5, relative=True, reciprocal=True).at(2.0)
    at_minus, at_plus = rng.ends()
    assert at_minus == pytest.approx(2.0 / 0.5)  # t = -1: the resistance 50 % lower
    assert at_plus == pytest.approx(2.0 / 1.5)
    with pytest.raises(ValueError, match="reaches zero"):
        uq.UncertainParameter("g", 1.0, relative=True, reciprocal=True).at(2.0)
    with pytest.raises(ValueError, match="> 0"):
        uq.UncertainParameter("g", 0.1, relative=True, reciprocal=True).at(-1.0)


def test_bounds_move_the_ends_and_truncate_the_draws() -> None:
    p = uq.UncertainParameter("eps", 0.03, lower=0.0, upper=1.0)
    assert p.at(0.01).ends() == pytest.approx((0.0, 0.04))
    assert p.at(0.99).ends() == pytest.approx((0.96, 1.0))
    u = np.linspace(0.0, 1.0, 1001)[:-1]
    values = p.at(0.01).draw(u)
    assert values.min() >= 0.0
    assert np.all(np.diff(values) >= 0.0)  # monotone in the probability
    with pytest.raises(ValueError, match="below lower"):
        p.at(-0.1)


@pytest.mark.parametrize(
    ("law", "std_of_t"),
    [("normal", 0.5), ("uniform", 1.0 / np.sqrt(3.0)), ("triangular", 1.0 / np.sqrt(6.0))],
)
def test_laws(law: str, std_of_t: float) -> None:
    rng = uq.UncertainParameter("x", 2.0, distribution=law).at(10.0)
    u = (np.arange(200_000) + 0.5) / 200_000
    values = rng.draw(u)
    assert values.mean() == pytest.approx(10.0, abs=1e-3)
    assert values.std() == pytest.approx(2.0 * std_of_t, rel=1e-3)
    if law != "normal":
        assert values.min() >= 8.0
        assert values.max() <= 12.0


def test_sigma_level() -> None:
    rng = uq.UncertainParameter("x", 3.0, sigma_level=3.0).at(0.0)
    u = (np.arange(100_000) + 0.5) / 100_000
    assert rng.draw(u).std() == pytest.approx(1.0, rel=1e-3)
    assert rng.draw(np.array([stats.norm.cdf(3.0)]))[0] == pytest.approx(3.0)


def test_split_law_for_asymmetric_ranges() -> None:
    rng = uq.UncertainParameter("x", 2.0, minus=1.0).at(0.0)
    values = rng.draw(np.array([0.5, stats.norm.cdf(2.0), stats.norm.cdf(-2.0)]))
    np.testing.assert_allclose(values, [0.0, 2.0, -1.0], atol=1e-12)


def test_items_and_groups() -> None:
    params = [
        uq.UncertainParameter("a", 0.1, group="contacts", nature="systematic"),
        uq.UncertainParameter("b", 0.1),
        uq.UncertainParameter("c", 0.1, group="contacts", nature="systematic"),
    ]
    items = items_of(params)
    assert [i.name for i in items] == ["contacts", "b"]
    assert items[0].members == (0, 2)
    assert items[0].nature is uq.Nature.SYSTEMATIC


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="plus"):
        uq.UncertainParameter("a", -0.1)
    with pytest.raises(ValueError, match="minus"):
        uq.UncertainParameter("a", 0.1, minus=float("nan"))
    with pytest.raises(ValueError, match="sigma_level"):
        uq.UncertainParameter("a", 0.1, sigma_level=0.0)
    with pytest.raises(ValueError, match="lower is above upper"):
        uq.UncertainParameter("a", 0.1, lower=1.0, upper=0.0)
    with pytest.raises(ValueError, match="not a valid Distribution"):
        uq.UncertainParameter("a", 0.1, distribution="cauchy")
    with pytest.raises(ValueError, match="more than once"):
        items_of([uq.UncertainParameter("a", 0.1), uq.UncertainParameter("a", 0.2)])
    with pytest.raises(ValueError, match="mixes"):
        items_of(
            [
                uq.UncertainParameter("a", 0.1, group="g"),
                uq.UncertainParameter("b", 0.1, group="g", nature="systematic"),
            ]
        )
    with pytest.raises(ValueError, match="name of a parameter"):
        items_of([uq.UncertainParameter("a", 0.1), uq.UncertainParameter("b", 0.1, group="a")])
