"""What changes between two models: nodes, values and couplings."""

from __future__ import annotations

import csv
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import pycanha as pc
import pycanha.tmm as pm

from .. import submodels

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


NEEDS_ONE_WAY = pytest.mark.skipif(
    not hasattr(pc.ThermalModel("probe").tmm, "one_way_couplings"),
    reason="this pycanha-core has no one-way couplings",
)


def build(order: Sequence[int] = (10, 15, 20, 99)) -> pc.ThermalModel:
    """Three diffusive nodes and a boundary, whose places in the model follow ``order``."""
    model = pc.ThermalModel("network")
    tmm = model.tmm
    for number in order:
        node = pm.Node(number)
        node.T = 280.0 + number
        node.capacity = 5.0 * number
        if number == 99:
            node.type = pm.NodeType.BOUNDARY
        tmm.add_node(node)
    tmm.nodes.set_qi(15, 3.0)
    tmm.add_conductive_coupling(10, 15, 0.1)
    tmm.add_conductive_coupling(15, 20, 0.2)
    tmm.add_radiative_coupling(10, 99, 0.5)
    tmm.add_radiative_coupling(20, 99, 0.6)
    return model


def test_a_model_is_the_same_as_itself_whatever_the_order_of_its_nodes() -> None:
    changes = pm.compare(build(), build((99, 20, 10, 15)))
    assert changes.identical
    assert str(changes) == "No changes in 4 nodes and their couplings (relative tolerance 1e-06)"


def test_the_values_of_the_nodes_that_change() -> None:
    before, after = build(), build((20, 15, 10, 99))
    after.tmm.nodes.set_C(20, 130.0)
    after.tmm.nodes.set_C(10, 50.0 * (1.0 + 1e-7))  # Inside the tolerance.
    after.tmm.nodes.set_qi(15, 0.0)
    after.tmm.nodes.set_T(99, 3.0)
    changes = pm.compare(before, after.tmm)
    assert set(changes.changes) == {"C", "QI", "T"}
    assert not changes.identical
    assert changes["C"].nodes == (("20",),)
    assert (changes["C"].first.tolist(), changes["C"].second.tolist()) == ([100.0], [130.0])
    assert changes["QI"].difference.tolist() == [-3.0]
    assert changes["T"].nodes == (("99",),)
    assert len(changes["QS"]) == 0


def test_the_couplings_that_change_appear_and_disappear() -> None:
    before, after = build(), build((15, 10, 99, 20))
    after.tmm.conductive_couplings.set_coupling_value(15, 10, 0.4)
    after.tmm.conductive_couplings.set_coupling_value(15, 20, 0.0)  # As if it were not there.
    after.tmm.add_conductive_coupling(20, 10, 0.7)
    after.tmm.add_radiative_coupling(10, 20, 0.0)
    changes = pm.compare(before, after)
    found = {frozenset(nodes): i for i, nodes in enumerate(changes["GL"].nodes)}
    assert set(found) == {frozenset(pair) for pair in (("10", "15"), ("15", "20"), ("10", "20"))}
    for pair, first, second in (("10 15", 0.1, 0.4), ("15 20", 0.2, 0.0), ("10 20", 0.0, 0.7)):
        row = found[frozenset(pair.split())]
        assert (changes["GL"].first[row], changes["GL"].second[row]) == (first, second)
    assert list(changes.changes) == ["GL"]
    assert "GL: 1 only in the first, 1 only in the second, 1 changed; the largest at" in str(
        changes
    )


def test_nodes_that_only_one_has_and_a_change_of_type() -> None:
    before, after = build((10, 15, 20, 99)), build((10, 15, 20, 99))
    node = pm.Node(30)
    after.tmm.add_node(node)
    after.tmm.add_conductive_coupling(30, 10, 1.5)
    after.tmm.nodes.set_type(20, pm.NodeType.BOUNDARY)
    changes = pm.compare(before, after)
    assert (changes.only_first, changes.only_second, changes.common) == ((), ("30",), 4)
    assert changes.types == {"20": ("DIFFUSIVE", "BOUNDARY")}
    assert changes["GL"].nodes == (("10", "30"),)
    # The other way round, and every value of the nodes in both is the same.
    back = pm.compare(after, before)
    assert (back.only_first, back.only_second) == (("30",), ())
    assert set(back.changes) == set(changes.changes) == {"GL"}


def test_the_nodes_of_a_submodel_are_matched_by_its_name() -> None:
    before = submodels.repeated_numbers(("panel", "box"))
    after = submodels.repeated_numbers(("box", "panel"))  # With the other id each.
    assert pm.compare(before, after).identical
    panel = after.tmm.submodel_id("panel")
    assert panel is not None
    after.tmm.nodes.set_C(2, 75.0, submodel=panel)
    after.tmm.conductive_couplings.set_coupling_value(1, 2, 3.0, submodel_1=panel, submodel_2=panel)
    changes = pm.compare(before, after)
    assert changes["C"].nodes == (("panel:2",),)
    assert changes["GL"].nodes == (("panel:1", "panel:2"),)
    alone = pm.compare(before, submodels.repeated_numbers(("panel",)))
    assert alone.only_first == ("box:1", "box:2", "box:9")


def test_the_tolerances() -> None:
    before, after = build(), build()
    after.tmm.radiative_couplings.set_coupling_value(10, 99, 0.51)
    after.tmm.nodes.set_qs(10, 1e-12)
    assert set(pm.compare(before, after).changes) == {"GR", "QS"}
    assert set(pm.compare(before, after, rtol=0.05).changes) == {"QS"}
    assert pm.compare(before, after, rtol=0.05, atol=1e-9).identical


def test_a_tolerance_for_one_entity_leaves_the_others_as_they_are() -> None:
    before, after = build(), build()
    after.tmm.radiative_couplings.set_coupling_value(10, 99, 0.51)
    after.tmm.nodes.set_T(10, 300.0)
    after.tmm.nodes.set_T(15, 295.05)
    changes = pm.compare(before, after, rtol={"GR": 0.05}, atol={"T": 0.1})
    assert changes["T"].nodes == (("10",),)
    assert set(changes.changes) == {"T"}
    assert "(relative tolerance 1e-06, 0.05 for GR; absolute tolerance 0, 0.1 for T)" in str(
        changes
    )
    with pytest.raises(KeyError, match="'KR' is not one of the entities"):
        pm.compare(before, after, rtol={"KR": 0.05})


@pytest.mark.parametrize("name", ["qi", "KL", "type"])
def test_an_entity_that_does_not_exist_is_an_error(name: str) -> None:
    with pytest.raises(KeyError, match="is not one of the entities"):
        pm.compare(build(), build())[name]


def test_values_that_are_not_finite() -> None:
    before, after = build(), build()
    for model, capacity, load in ((before, math.nan, 5.0), (after, math.nan, math.nan)):
        model.tmm.nodes.set_C(10, capacity)
        model.tmm.nodes.set_qr(15, load)
        model.tmm.nodes.set_qa(20, math.inf if model is after else 1.0)
    changes = pm.compare(before, after)
    assert set(changes.changes) == {"QR", "QA"}
    assert "QR: 1 changed; the largest at 15, 5 -> nan" in str(changes)


def test_models_without_nodes() -> None:
    empty = pc.ThermalModel("empty")
    assert pm.compare(empty, empty).identical
    changes = pm.compare(build(), empty)
    assert changes.only_first == ("10", "15", "20", "99")
    assert (len(changes["GL"]), len(changes["GR"])) == (2, 2)


def test_every_change_in_the_csv(tmp_path: Path) -> None:
    before, after = build(), build((10, 15, 99))
    after.tmm.nodes.set_type(15, pm.NodeType.BOUNDARY)
    after.tmm.nodes.set_C(10, 60.0)
    pm.compare(before, after).to_csv(tmp_path / "changes.csv")
    with (tmp_path / "changes.csv").open(encoding="utf-8") as handle:
        rows = [tuple(row.values()) for row in csv.DictReader(handle)]
    assert rows == [
        ("type", "20", "", "present", "", ""),
        ("type", "15", "", "DIFFUSIVE", "BOUNDARY", ""),
        ("C", "10", "", "50", "60", "10"),
        ("GL", "15", "20", "0.2", "0", "-0.2"),
        ("GR", "20", "99", "0.6", "0", "-0.6"),
    ]


@NEEDS_ONE_WAY
def test_one_way_couplings_and_the_stefan_boltzmann_constant() -> None:
    before: Any = build().tmm
    after: Any = build((20, 15, 10, 99)).tmm
    before.one_way_couplings.add_coupling(10, 15, 2.0)
    after.one_way_couplings.add_coupling(15, 10, 2.0)
    after.stefan_boltzmann = 5.7e-8
    changes = pm.compare(before, after)
    # The direction counts: one coupling goes and another comes.
    assert dict(zip(changes["GF"].nodes, changes["GF"].difference.tolist(), strict=True)) == {
        ("10", "15"): -2.0,
        ("15", "10"): 2.0,
    }
    assert changes["STEFAN"].nodes == ((),)
    np.testing.assert_array_equal(changes["STEFAN"].second, [5.7e-8])


@NEEDS_ONE_WAY
def test_one_way_couplings_beside_submodels() -> None:
    before: Any = submodels.repeated_numbers().tmm
    after: Any = submodels.repeated_numbers().tmm
    for tmm in (before, after):
        tmm.one_way_couplings.add_coupling(9, 1, 0.5)
    after.one_way_couplings.add_coupling(1, 2, 2.0)
    after.one_way_couplings.set_coupling_value(9, 1, 0.75)
    changes = pm.compare(before, after)
    assert list(changes.changes) == ["GF"]
    assert dict(zip(changes["GF"].nodes, changes["GF"].difference.tolist(), strict=True)) == {
        ("9", "1"): 0.25,
        ("1", "2"): 2.0,
    }
