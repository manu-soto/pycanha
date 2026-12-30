"""The conductors between two node sets, found through an index by node (own numbers)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.ops import OpsUnsupportedError, ThermalModelView, default_library
from pycanha.io.esatan.ops import network as ops_network
from pycanha.io.esatan.ops.network import CouplingIndex, conductors_between
from pycanha.tmm import keys as node_keys

from .blocks import run_block

if TYPE_CHECKING:
    from collections.abc import Collection

GL = {(10, 20): 0.5, (20, 30): 0.25, (30, 40): 0.1, (20, 40): 0.2}
GR = {(10, 30): 0.1, (20, 40): 0.4}

type Rows = list[tuple[int, int, float]]


@pytest.fixture
def model() -> ThermalModel:
    tm = ThermalModel("index")
    for number in (30, 10, 40, 20, 50):
        node = pcc.tmm.Node(number)
        node.T = 250.0 + number
        tm.tmm.add_node(node)
    for (a, b), value in GL.items():
        tm.tmm.add_conductive_coupling(a, b, value)
    for (a, b), value in GR.items():
        tm.tmm.add_radiative_coupling(a, b, value)
    for name in ("Q1", "Q2", "Q3"):
        tm.tmm.parameters.add_parameter(name, 0.0)
    return tm


def _expected(rows: Rows, first: Collection[int], second: Collection[int]) -> Rows:
    both = [(i, j, g) for a, b, g in rows for i, j in ((a, b), (b, a))]
    return sorted(row for row in both if row[0] in first and row[1] in second)


def _rows(found: tuple[np.ndarray, np.ndarray, np.ndarray]) -> Rows:
    return sorted(zip(*(array.tolist() for array in found), strict=True))


def test_the_index_finds_what_a_full_scan_finds() -> None:
    rng = np.random.default_rng(7)
    a, b = np.triu_indices(40, 1)
    chosen = rng.choice(a.size, 300, replace=False)
    first, second = 3 * a[chosen] + 5, 3 * b[chosen] + 5
    values = rng.random(300)
    rows = list(zip(first.tolist(), second.tolist(), values.tolist(), strict=True))
    index = CouplingIndex(first, second)
    every = [3 * k + 5 for k in range(40)]
    for size_1, size_2 in ((1, 1), (1, 40), (40, 2), (7, 12), (40, 40)):
        one = rng.choice(every, size_1, replace=False).tolist()
        two = rng.choice(every, size_2, replace=False).tolist()
        i, j, conductor = index.between(set(one), two)
        assert _rows((i, j, values[conductor])) == _expected(rows, one, two)


@pytest.mark.parametrize("sets", [(set(), {5}), ({4, 6, 1000}, {5, 8}), ({5}, set())])
def test_sets_without_a_conductor_give_nothing(sets: tuple[set[int], set[int]]) -> None:
    index = CouplingIndex(np.array([5]), np.array([8]))
    assert [len(array) for array in index.between(*sets)] == [0, 0, 0]
    none = CouplingIndex(np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    assert [len(array) for array in none.between({5}, {8})] == [0, 0, 0]


def test_the_view_reads_present_values(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    rows = [(a, b, g) for (a, b), g in GL.items()]
    assert _rows(view.conductors_between("GL", {10, 20}, {20, 30, 40, 50})) == _expected(
        rows, {10, 20}, {20, 30, 40, 50}
    )
    model.tmm.conductive_couplings.set_coupling_value(20, 30, 7.0)
    assert _rows(view.conductors_between("GL", {30}, {20})) == [(30, 20, 7.0)]


def test_the_view_sees_a_conductor_added_later(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    assert _rows(view.conductors_between("GR", {50}, {10, 20})) == []
    model.tmm.add_radiative_coupling(20, 50, 0.3)
    assert _rows(view.conductors_between("GR", {50}, {10, 20})) == [(50, 20, 0.3)]


def test_nodes_of_submodels_are_found_by_key(model: ThermalModel) -> None:
    panel = model.tmm.add_submodel("panel")
    node = pcc.tmm.Node(10)
    node.T = 300.0
    model.tmm.add_node(node, submodel=panel)
    model.tmm.conductive_couplings.add_coupling(10, 10, 0.75, submodel_1=0, submodel_2=panel)
    key = node_keys.parse(model.tmm, "panel:10")
    assert key is not None
    view = ThermalModelView(model)
    assert _rows(view.conductors_between("GL", {10}, {20, key})) == [(10, 20, 0.5), (10, key, 0.75)]


def test_a_network_of_another_view_is_read_through_its_couplings() -> None:
    class Plain:
        def couplings(self, kind: str) -> Rows:
            return [(1, 2, 0.5), (2, 3, 0.25)] if kind == "GL" else []

    assert _rows(conductors_between(Plain(), "GL", {2}, {1, 2, 3})) == [(2, 1, 0.5), (2, 3, 0.25)]
    assert _rows(conductors_between(Plain(), "GR", {2}, {1, 2, 3})) == []


def test_other_conductor_kinds_are_refused(model: ThermalModel) -> None:
    with pytest.raises(OpsUnsupportedError):
        ThermalModelView(model).conductors_between("GF", {10}, {20})


def test_heat_flows_do_not_read_every_conductor(
    model: ThermalModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A report block of hundreds of flows sorts the network once, not at every call."""
    view = ThermalModelView(model)
    reads: list[str] = []
    whole = node_keys.coupling_keys
    monkeypatch.setattr(node_keys, "coupling_keys", lambda c: reads.append("read") or whole(c))
    flows = [
        "Q1 = Q1 + FLUXL(D10, D20, D30, D40)",
        "Q2 = Q2 + FLUXR(D10, D20, D30, D40)",
        "Q3 = Q3 + FLUXGT('#10', CURRENT, ' ', CURRENT)",
    ]
    run_block(view, *(flows * 20), library=default_library())
    assert len(reads) == 2  # GL and GR, once each
    linear = 0.25 * 10.0 + 0.2 * 20.0  # GL(20, 30) and GL(20, 40), T = 250 + number
    total = model.tmm.parameters.get_parameter("Q1")
    assert total == pytest.approx(20 * linear, rel=1e-14)


def test_the_same_request_is_searched_once() -> None:
    """In any order of its nodes, and the kept arrays cannot be written."""
    index = CouplingIndex(np.array([5, 8, 5]), np.array([8, 11, 11]))
    found = index.joined([5, 8], [11])
    assert index.joined((8, 5), {11}) is found
    assert index.joined([11], [5, 8]) is not found
    assert _rows((found.first, found.second, found.conductor)) == [(5, 11, 2), (8, 11, 1)]
    with pytest.raises(ValueError, match="read-only"):
        found.first[0] = 0


def test_the_ends_name_each_node_once() -> None:
    found = CouplingIndex(np.array([5, 8, 5]), np.array([8, 11, 11])).joined({5, 8}, {8, 11})
    nodes, at_first, at_second = found.ends
    assert nodes == [5, 8, 11]
    assert [nodes[k] for k in at_first] == found.first.tolist()
    assert [nodes[k] for k in at_second] == found.second.tolist()


def test_what_an_index_keeps_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ops_network, "KEPT", 7)
    index = CouplingIndex(np.arange(1, 10), np.arange(2, 11))
    small = index.joined({1}, {2})  # two nodes and a conductor: 3
    assert index.joined({1}, {2}) is small
    other = index.joined({2}, {3})
    assert index.joined({1}, {2}) is small
    index.joined({3}, {4})  # 9 in all: the others are let go
    assert index.joined({1}, {2}) is not small
    assert index.joined({2}, {3}) is not other
    large = index.joined({1, 2, 3, 4}, {5, 6, 7, 8})  # more than is kept
    again = index.joined({1, 2, 3, 4}, {5, 6, 7, 8})
    assert again is not large
    assert _rows((again.first, again.second, again.conductor)) == [(4, 5, 3)]


def test_a_flow_asked_again_follows_the_network(model: ThermalModel) -> None:
    """Values, temperatures and conductors changed between two requests of one flow."""
    view, tmm = ThermalModelView(model), model.tmm
    flow = "Q1 = FLUXL(D10, D20, D30, D40)"

    def asked() -> float:
        run_block(view, flow, library=default_library())
        value = tmm.parameters.get_parameter("Q1")
        assert isinstance(value, float)
        return value

    assert asked() == pytest.approx(0.25 * 10.0 + 0.2 * 20.0, rel=1e-14)
    tmm.conductive_couplings.set_coupling_value(20, 30, 7.0)
    assert asked() == pytest.approx(7.0 * 10.0 + 0.2 * 20.0, rel=1e-14)
    tmm.nodes.set_T(40, 390.0)
    assert asked() == pytest.approx(7.0 * 10.0 + 0.2 * 120.0, rel=1e-14)
    tmm.add_conductive_coupling(10, 40, 0.5)
    assert asked() == pytest.approx(7.0 * 10.0 + 0.2 * 120.0 + 0.5 * 130.0, rel=1e-14)


def test_a_view_that_finds_conductors_its_own_way() -> None:
    class Own:
        def couplings(self, kind: str) -> Rows:
            raise AssertionError(kind)

        def conductors_between(
            self, kind: str, first: Collection[int], second: Collection[int]
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            assert (kind, set(first), set(second)) == ("GL", {2}, {1, 3})
            return np.array([2, 2]), np.array([1, 3]), np.array([0.5, 0.25])

    assert _rows(conductors_between(Own(), "GL", {2}, {1, 3})) == [(2, 1, 0.5), (2, 3, 0.25)]
