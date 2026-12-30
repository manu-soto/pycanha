"""What readings determine, from derivatives written by hand."""

from __future__ import annotations

import numpy as np
import pytest

from pycanha import correlation as co
from pycanha.correlation.identifiability import identify


def known(
    weighed: object, *, names: str = "abcdefgh", threshold: float = 0.25
) -> co.Identifiability:
    """The answer for derivatives over the uncertainty, by half-width of each range."""
    s = np.array(weighed, dtype=float)
    parameters = [co.FitParameter(n, 0.0, 2.0) for n in names[: s.shape[1]]]
    return identify(parameters, np.zeros(s.shape[1]), s, threshold)


def test_a_reading_per_parameter() -> None:
    answer = known(np.diag([100.0, 10.0, 0.1]))
    np.testing.assert_allclose(answer.sigma, 1.0 / np.sqrt(np.array([1e4, 1e2, 1e-2]) + 3.0))
    np.testing.assert_allclose(answer.values, 1.0)
    np.testing.assert_allclose(answer.correlation, np.eye(3), atol=1e-12)
    assert answer.determined == ("a", "b")
    assert answer.unseen == ("c",)
    assert answer.entangled == ()


def test_no_reading_leaves_the_bounds() -> None:
    answer = known(np.zeros((1, 2)))
    np.testing.assert_allclose(answer.range_left, 1.0)
    np.testing.assert_allclose(answer.sigma, 1.0 / np.sqrt(3.0))
    assert answer.unseen == ("a", "b")


def test_a_sum_of_many() -> None:
    """Only the sum of five is read: any one of them needs the other four."""
    answer = known([[100.0] * 5])
    assert answer.determined == ()
    (group,) = answer.entangled
    assert group.parameters == tuple("abcde")
    assert sum(group.trade_off.values()) == pytest.approx(0.0, abs=1e-2)
    assert answer.verdict("b") == "not told apart from a, c, d, e"


def test_two_pairs_and_one_unseen_stay_apart() -> None:
    answer = known([[100.0, 0.0, 0.0, 100.0, 0.0], [0.0, 50.0, 0.0, 0.0, -80.0]])
    assert [g.parameters for g in answer.entangled] == [("a", "d"), ("b", "e")]
    assert answer.unseen == ("c",)
    trade = answer.entangled[1].trade_off
    assert trade["b"] / trade["e"] == pytest.approx(1.6, rel=1e-2)


def test_a_weak_parameter_hidden_by_a_strong_one() -> None:
    """b is known, whatever a is; a is not, because of the little that is left open of b."""
    answer = known([[10.0, 100.0]])
    assert answer.determined == ("b",)
    (group,) = answer.entangled
    assert group.parameters == ("a", "b")


def test_a_weak_parameter_hidden_by_two() -> None:
    """With one of the strong ones known, the reading that is left free does not say enough of
    a; with both known, the two readings do."""
    answer = known([[5.0, 50.0, 0.0], [5.0, 0.0, 50.0]])
    assert answer.determined == ("b", "c")
    (group,) = answer.entangled
    assert group.parameters == ("a", "b", "c")


def test_a_second_reading_tells_a_pair_apart() -> None:
    assert known([[100.0, 100.0]]).determined == ()
    assert known([[100.0, 100.0], [100.0, 80.0]]).determined == ("a", "b")


def test_the_example_stays_within_the_uncertainty() -> None:
    rng = np.random.default_rng(4)
    s = rng.normal(size=(30, 4)) * 20.0
    s[:, 3] = 2.0 * s[:, 0] - s[:, 1] + 0.05 * rng.normal(size=30)
    answer = known(s)
    (group,) = answer.entangled
    assert group.parameters == ("a", "b", "d")
    change = np.array([group.trade_off.get(name, 0.0) for name in "abcd"])
    assert np.linalg.norm(s @ change) < 1.0


def test_what_has_to_follow_is_in_the_example() -> None:
    """a and b only keep the readings still if c, which the test determines, moves with them."""
    s = np.array([[100.0, 100.0, 30.0], [0.0, 3.0, 40.0]])
    answer = known(s)
    (group,) = answer.entangled
    assert group.parameters == ("a", "b")
    assert answer.determined == ("c",)
    assert set(group.trade_off) == {"a", "b", "c"}
    change = np.array([group.trade_off[name] for name in "abc"])
    assert np.linalg.norm(s @ change) <= 1.0


@pytest.mark.parametrize("log", [False, True])
def test_no_example_moves_the_readings(log: bool) -> None:
    """Whatever the derivatives: to first order, by less than the uncertainty. And it is no
    small change: most of what is left open of one of the group."""
    rng = np.random.default_rng(11)
    groups = 0
    for _ in range(300):
        count = int(rng.integers(2, 7))
        s = rng.normal(size=(int(rng.integers(1, 6)), count)) * 10.0 ** rng.uniform(-1, 3, count)
        parameters = [co.FitParameter(n, 0.1, 10.0, log=log) for n in "abcdef"[:count]]
        positions = rng.uniform(-0.9, 0.9, count)
        answer = identify(parameters, positions, s, 0.25)
        slopes = [p.slope(u) for p, u in zip(parameters, positions, strict=True)]
        for group in answer.entangled:
            groups += 1
            assert set(group.parameters) <= set(group.trade_off)
            change = np.array([group.trade_off.get(p.name, 0.0) for p in parameters])
            assert np.linalg.norm(s @ (change / slopes)) <= 1.0
            assert np.max(np.abs(change) / answer.sigma) > 0.89
    assert groups > 100


def test_threshold() -> None:
    assert known([[4.0]]).determined == ()
    assert known([[4.0]], threshold=0.5).determined == ("a",)


def test_logarithmic_parameter() -> None:
    parameter = co.FitParameter("g", 0.1, 10.0, log=True)
    assert parameter.value(0.0) == pytest.approx(1.0)
    assert parameter.position(10.0) == pytest.approx(1.0)
    assert parameter.value(-1.0) == 0.1
    step = 1e-6
    slope = (parameter.value(0.3 + step) - parameter.value(0.3 - step)) / (2.0 * step)
    assert parameter.slope(0.3) == pytest.approx(slope, rel=1e-6)
    answer = identify([parameter], np.array([0.0]), np.array([[100.0]]), 0.3)
    # A hundredth of the half-width of the range, ln(10), of a value of 1.
    assert answer.sigma[0] == pytest.approx(np.log(10.0) / 100.0, rel=1e-3)


def test_printed() -> None:
    text = str(known([[100.0, 100.0, 0.0]]))
    assert "not told apart from b" in text
    assert "not seen by the sensors" in text
    assert "The sensors do not notice this change, made at once: a +0.408, b -0.408." in text
