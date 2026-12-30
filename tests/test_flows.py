"""Heat between groups of nodes, against the sums of the core over the same nodes."""

from __future__ import annotations

import csv
from itertools import permutations
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy import sparse

import pycanha as pc
import pycanha.tmm as pm
from pycanha import flows, gmm

from . import submodels

if TYPE_CHECKING:
    from pathlib import Path

Attribute = pm.DataModelAttribute
GROUPS: dict[str, str | int | list[int | str]] = {"Hot": "1-4", "Cold": [5, "6", 7], "Space": 99}


def network(*, one_way: bool = False) -> pc.ThermalModel:
    """Nodes 1 to 9 and 99 (boundary), with a conductor of each kind between almost all."""
    model = pc.ThermalModel("network")
    tmm = model.tmm
    rng = np.random.default_rng(3)
    # The boundary node goes first, for an internal order that is not that of the numbers.
    numbers = [99, *range(9, 0, -1)]
    for number in numbers:
        node = pm.Node(number)
        if number == 99:
            node.type = pm.NodeType.BOUNDARY
        node.T = 3.0 if number == 99 else rng.uniform(250.0, 320.0)
        node.capacity = 500.0
        node.qi = 5.0
        tmm.add_node(node)
    for one, other in permutations(numbers, 2):
        if (one + other) % 5 == 0:  # Written from either end.
            continue
        if one * 7 % 5 < other * 7 % 5:
            tmm.conductive_couplings.add_coupling(one, other, rng.uniform(0.1, 2.0))
            tmm.radiative_couplings.add_coupling(one, other, rng.uniform(0.01, 0.3))
    if one_way:
        tmm.one_way_couplings.add_coupling(1, 5, 0.7)
        tmm.one_way_couplings.add_coupling(2, 6, 0.4)
        tmm.one_way_couplings.add_coupling(99, 7, 0.2)
        tmm.one_way_couplings.add_coupling(1, 2, 9.0)  # Inside a group.
    return model


def transient(
    model: pc.ThermalModel, attributes: set[pm.DataModelAttribute], name: str = "run"
) -> pm.DataModel:
    solver = model.solvers.transient.crank_nicolson
    solver.output_name = name
    solver.output_attributes = {Attribute.T, *attributes}
    solver.set_simulation_time(0.0, 600.0, 10.0, 100.0)
    solver.initialize()
    solver.solve()
    return solver.output_model


def whole_of(data: pm.DataModel) -> sparse.csr_array:
    """The conductive couplings at the first of its times."""
    return sparse.csr_array(data.conductive_couplings.at(0))


def test_the_flows_are_those_of_the_core() -> None:
    model = network(one_way=True)
    table = flows.evaluate(model, GROUPS)
    nodes = {"Hot": [1, 2, 3, 4], "Cold": [5, 6, 7], "Space": [99], "rest": [8, 9]}
    assert table.groups == tuple(nodes)
    assert table.times is None
    tmm = model.tmm
    for first, second in permutations(nodes, 2):
        flow = table[first, second]
        ends = nodes[second], nodes[first]  # The core gives the heat into its first group.
        assert flow.conductive == pytest.approx(tmm.flow_conductive(*ends), rel=1e-12)
        assert flow.radiative == pytest.approx(tmm.flow_radiative(*ends), rel=1e-12)
        one_way = sum(tmm.flow_one_way(up, down) for up in nodes[first] for down in nodes[second])
        assert flow.one_way == pytest.approx(one_way, rel=1e-12)
        assert flow.total == pytest.approx(flow.conductive + flow.radiative + one_way)
        assert table.history(first, second) == pytest.approx([flow.total])
    both = table["Hot", "Cold"], table["Cold", "Hot"]
    assert [flow.GF for flow in both] == pytest.approx([1.1, 0.0])


def test_the_conductors_are_the_sums_between_the_groups() -> None:
    model = pc.ThermalModel("small")
    for number in (1, 2, 3):
        node = pm.Node(number)
        node.T = 300.0
        model.tmm.add_node(node)
    model.tmm.conductive_couplings.add_coupling(1, 2, 5.0)  # Inside a group.
    model.tmm.conductive_couplings.add_coupling(3, 1, 0.5)
    model.tmm.conductive_couplings.add_coupling(2, 3, 0.25)
    model.tmm.radiative_couplings.add_coupling(3, 2, 0.1)
    (row,) = flows.evaluate(model, {"A": "1 2", "B": 3})
    assert row == flows.Flow("A", "B", GL=0.75, GR=0.1)
    # The other way the conductors are the same, and the heat changes its sign.
    model.tmm.nodes.set_T(3, 290.0)
    table = flows.evaluate(model.tmm, {"A": "1 2", "B": 3})
    assert table["A", "B"].conductive == pytest.approx(7.5)
    assert table["B", "A"].conductive == pytest.approx(-7.5)
    assert table["B", "A"].GL == 0.75


def test_a_steady_state_gives_away_what_is_dissipated() -> None:
    model = network()
    solver = model.solvers.steady.steady_state
    solver.initialize()
    solver.solve()
    table = flows.evaluate(model, GROUPS)
    given = {
        name: sum(table[name, other].total for other in table.groups if other != name)
        for name in table.groups
    }
    assert given["Hot"] == pytest.approx(4 * 5.0, abs=1e-3)
    assert given["Cold"] == pytest.approx(3 * 5.0, abs=1e-3)
    assert given["rest"] == pytest.approx(2 * 5.0, abs=1e-3)


def test_the_nodes_of_no_group_are_the_rest_unless_left_out() -> None:
    model = network()
    assert flows.evaluate(model, GROUPS).groups == ("Hot", "Cold", "Space", "rest")
    assert flows.evaluate(model, GROUPS, rest="Others").groups[-1] == "Others"
    assert flows.evaluate(model, {"rest": "1-4"}).groups == ("rest", "rest (2)")
    table = flows.evaluate(model, GROUPS, rest=None)
    assert table.groups == tuple(GROUPS)
    assert {(row.first, row.second) for row in table} == {
        ("Hot", "Cold"),
        ("Hot", "Space"),
        ("Cold", "Space"),
    }
    # Nothing is left for another group.
    assert flows.evaluate(model, {"All": "1-9", "Space": 99}).groups == ("All", "Space")


def test_the_nodes_of_submodels_are_told_apart() -> None:
    model = submodels.repeated_numbers()
    panel = model.tmm.submodel_id("panel")
    assert panel is not None
    model.tmm.conductive_couplings.add_coupling(1, 2, 0.5, submodel_1=0, submodel_2=panel)
    table = flows.evaluate(model, {"Bare": "1-9", "Panel": "PANEL:1-9"}, rest=None)
    (row,) = table
    # Node 1 is at 291 K and node 2 of the panel at 312 K.
    assert row.conductive == pytest.approx(0.5 * (291.0 - 312.0))


@pytest.mark.parametrize("stored", [True, False])
def test_the_flows_of_a_transient(stored: bool) -> None:
    model = network()
    data = transient(model, {Attribute.KL, Attribute.KR} if stored else set())
    # What the nodes hold at the end is not what is asked for.
    model.tmm.nodes.set_T(1, 1000.0)
    reference = transient(network(), {Attribute.KL, Attribute.KR})
    into_cold = reference.flow_conductive([5, 6, 7], [1, 2, 3, 4], 0.0, 600.0)
    radiated = reference.flow_radiative([99], [1, 2, 3, 4], 0.0, 600.0)

    table = flows.evaluate(model, GROUPS, data)
    assert table.from_model == (() if stored else ("GL", "GR"))
    assert table.times == pytest.approx(into_cold[:, 0])
    assert table.history("Hot", "Cold", "conductive") == pytest.approx(into_cold[:, 1])
    assert table.history("Cold", "Hot", "conductive") == pytest.approx(-into_cold[:, 1])
    assert table.history("Hot", "Space", "radiative") == pytest.approx(radiated[:, 1])
    average = np.trapezoid(into_cold[:, 1], into_cold[:, 0]) / 600.0
    assert table["Hot", "Cold"].conductive == pytest.approx(average)

    late = flows.evaluate(model, GROUPS, "run", start=200.0 + 1e-10, end=400.0)
    assert late.times == pytest.approx([200.0, 300.0, 400.0])
    weights = [0.25, 0.5, 0.25]
    assert late["Hot", "Cold"].conductive == pytest.approx(weights @ into_cold[2:5, 1])
    # The nearest of the stored times.
    one = flows.evaluate(model, GROUPS, "run", time=290.0)
    assert one.times == pytest.approx([300.0])
    assert one["Hot", "Cold"].conductive == pytest.approx(into_cold[3, 1])


def test_the_conductors_of_each_time_are_those_the_run_stored() -> None:
    model = pc.ThermalModel("small")
    for number in (5, 1):
        model.tmm.add_node(pm.Node(number))
    model.tmm.conductive_couplings.add_coupling(5, 1, 100.0)
    data = pm.DataModel([1, 5])
    data.T.resize(2, 2)
    data.T.times[:] = [0.0, 10.0]
    data.T.values[:] = [[300.0, 290.0], [300.0, 290.0]]
    for time, value in ((0.0, 1.0), (10.0, 3.0)):
        matrix = sparse.csr_matrix(np.array([[0.0, value], [value, 0.0]]))
        data.conductive_couplings.push_back(time, matrix)
    table = flows.evaluate(model, {"A": 1, "B": 5}, data)
    assert table.history("A", "B") == pytest.approx([10.0, 30.0])
    (row,) = table
    assert (row.GL, row.conductive) == pytest.approx((2.0, 20.0))
    assert table.from_model == ()


def test_the_table_as_text_and_as_csv(tmp_path: Path) -> None:
    model = network(one_way=True)
    text = str(flows.evaluate(model, GROUPS))
    lines = text.splitlines()
    assert lines[0].split() == [
        "From",
        "To",
        "GL",
        "GR",
        "GF",
        "Conductive",
        "Radiative",
        "One-way",
        "Total",
    ]
    assert lines[-1] == "Heat from the first group to the second; negative, the other way."
    assert len(lines) == 2 + 7 + 1  # Every two groups, and the couplings from space to a group.
    # Without one-way couplings they have no column.
    data = transient(network(), set())
    plain = str(flows.evaluate(network(), GROUPS, data))
    assert "GF" not in plain
    assert "average from 0 to 600 s" in plain
    assert "GL and GR as the model has them now" in plain
    assert "at 100 s" in str(flows.evaluate(network(), GROUPS, data, time=100.0))

    table = flows.evaluate(model, GROUPS)
    table.to_csv(tmp_path / "flows.csv")
    with (tmp_path / "flows.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [(row["from"], row["to"]) for row in rows] == [(row.first, row.second) for row in table]
    for row, flow in zip(rows, table, strict=True):
        assert float(row["GL_W_per_K"]) == pytest.approx(flow.GL)
        assert float(row["GR_m2"]) == pytest.approx(flow.GR)
        assert float(row["GF_W_per_K"]) == pytest.approx(flow.GF)
        assert float(row["total_W"]) == pytest.approx(flow.total)


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        ({}, "no groups"),
        ({"A": "1 20-30"}, "A: the model has no node 20-30"),
        ({"A": "1", "B": "box:1"}, "B: the model has no node box:1"),
        ({"A": "1 box:7 20"}, "A: the model has no node box:7"),
        ({"A": "1 20 box:7"}, "A: the model has no node 20"),
        ({"A": "1..3"}, "A: '1..3' is not a node"),
        ({"A": []}, "A: it has no nodes"),
        ({"A": "1-4", "B": "4-6"}, "B: node 4 is also in A"),
    ],
)
def test_groups_that_cannot_be_are_refused(
    groups: dict[str, str | int | list[int | str]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        flows.evaluate(network(), groups)


def test_results_that_cannot_be_are_refused() -> None:
    model = network()
    data = transient(model, set())
    with pytest.raises(KeyError, match="no data model 'other' in the model"):
        flows.evaluate(model, GROUPS, "other")
    asked = "'run' has no temperatures at the time asked for; they go from 0 to 600"
    with pytest.raises(ValueError, match=asked):
        flows.evaluate(model, GROUPS, "run", time=700.0)
    asked = "no temperatures stored between the times asked for; they go from 0 to 600"
    with pytest.raises(ValueError, match=asked):
        flows.evaluate(model, GROUPS, "run", start=210.0, end=290.0)
    with pytest.raises(ValueError, match="start \\(400 s\\) is after end \\(200 s\\)"):
        flows.evaluate(model, GROUPS, "run", start=400.0, end=200.0)
    with pytest.raises(ValueError, match="the data model has no temperatures"):
        flows.evaluate(model, GROUPS, pm.DataModel([1, 2]))
    with pytest.raises(ValueError, match="give either time, or start and end"):
        flows.evaluate(model, GROUPS, "run", time=0.0, end=10.0)
    with pytest.raises(ValueError, match="for the results of a transient"):
        flows.evaluate(model, GROUPS, time=0.0)
    model.tmm.add_node(pm.Node(50))
    with pytest.raises(ValueError, match="not of this model: it has no node 50"):
        flows.evaluate(model, GROUPS, data)
    data.T.values[-1] = 0.0
    with pytest.raises(ValueError, match="was its run interrupted"):
        flows.evaluate(network(), GROUPS, data)
    with pytest.raises(KeyError, match="no group 'Warm'"):
        _ = flows.evaluate(network(), GROUPS)["Hot", "Warm"]
    with pytest.raises(ValueError, match="'heat' is not a kind of flow"):
        flows.evaluate(network(), GROUPS).history("Hot", "Cold", "heat")


def test_a_node_that_only_the_results_have_is_left_out() -> None:
    model = network()
    data = transient(model, {Attribute.KL, Attribute.KR})
    whole = flows.evaluate(model, GROUPS, data)
    other = network()
    other.tmm.nodes.remove_node(9)
    table = flows.evaluate(other, GROUPS, data)
    # Only the last group, which had node 9, gives something else.
    for first, second in permutations(GROUPS, 2):
        assert table[first, second] == whole[first, second]
    assert table["Hot", "rest"].GL < whole["Hot", "rest"].GL


def test_couplings_stored_from_one_node_alone_are_refused() -> None:
    model = network()
    data = transient(model, {Attribute.KL})
    halves = pm.DataModel(data.node_numbers)
    halves.T.resize(1, len(data.node_numbers))
    halves.T.values[:] = 300.0
    halves.conductive_couplings.push_back(0.0, sparse.csr_matrix(sparse.triu(whole_of(data))))
    with pytest.raises(ValueError, match="each of its couplings from both nodes"):
        flows.evaluate(model, GROUPS, halves)


def test_two_states_at_the_same_time_are_told_apart_by_their_place() -> None:
    model = network()
    numbers = [int(key) for key in model.tmm.nodes.node_keys()]
    data = pm.DataModel(numbers)
    data.T.resize(3, len(numbers))
    data.T.times[:] = [0.0, 0.0, 1234567.0]
    data.T.values[:] = 300.0
    data.T.values[1, numbers.index(1)] = 400.0
    groups = flows.GroupedNetwork(model, {"One": 1})
    joined = groups.evaluate()["One", "rest"].GL
    found = [groups.at_step(data, step)["One", "rest"].conductive for step in range(3)]
    assert found == pytest.approx([0.0, 100.0 * joined, 0.0])
    assert "at 1234567 s" in str(groups.at_step(data, 2))
    with pytest.raises(ValueError, match="has 3 times, and none in place 3"):
        groups.at_step(data, 3)


def test_the_groups_are_not_of_a_model_with_other_nodes() -> None:
    model = network()
    groups = flows.GroupedNetwork(model, GROUPS)
    model.tmm.nodes.set_T(1, 400.0)
    assert groups.evaluate()["Hot", "Cold"] == flows.evaluate(model, GROUPS)["Hot", "Cold"]
    model.tmm.add_node(pm.Node(50))
    with pytest.raises(ValueError, match="the nodes of the model have changed"):
        groups.evaluate()


# -- the groups of a whole model -------------------------------------------------


def panel(name: str, first: int, height: float = 0.0) -> gmm.GeometryItem:
    """A rectangle of two faces a side: nodes ``first`` and ``first + 1`` on side 1."""
    mesh = gmm.ThermalMesh([0.0, 0.5, 1.0], [0.0, 1.0])
    mesh.node1_start = first
    mesh.node2_start = first + 10
    mesh.node1_step = mesh.node2_step = 1
    return gmm.GeometryItem(
        name, gmm.Rectangle((0, 0, height), (2, 0, height), (0, 1, height)), mesh
    )


def with_nodes(model: pc.ThermalModel, *numbers: int, boundary: int = 99) -> pc.ThermalModel:
    for number in (*numbers, boundary):
        node = pm.Node(number)
        if number == boundary:
            node.type = pm.NodeType.BOUNDARY
        model.tmm.add_node(node)
    return model


def test_the_default_groups_are_the_parts_of_the_geometry() -> None:
    model = pc.ThermalModel("satellite")
    wing = gmm.GeometryGroup("wing", [panel("left", 100), panel("right", 200, 1.0)])
    body = gmm.GeometryGroup("satellite", [wing, panel("body", 300, 2.0)])
    model.gmm.add(body)
    with_nodes(model, 100, 101, 110, 111, 200, 201, 210, 211, 300, 301, 400)
    # Side 2 of the body has nodes 310 and 311, which the network does not.
    groups = flows.default_groups(model)
    assert groups == {
        "wing": [str(n) for start in (100, 110, 200, 210) for n in (start, start + 1)],
        "body": ["300", "301"],
        "node 99": ["99"],
    }
    assert flows.evaluate(model, groups).groups == ("wing", "body", "node 99", "rest")


def test_a_node_of_two_parts_goes_with_the_first(monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[str] = []
    monkeypatch.setattr(pc.log, "warning", said.append)
    model = pc.ThermalModel("shared")
    model.gmm.add(panel("strut", 100))
    model.gmm.add(panel("strap", 101, 1.0))
    model.gmm.add(panel("cover", 101, 2.0))
    with_nodes(model, 100, 101, 102)
    assert flows.default_groups(model) == {
        "strut": ["100", "101"],
        "strap": ["102"],
        "node 99": ["99"],
    }
    assert len(said) == 1
    assert "2 of the nodes" in said[0]


def test_a_model_without_nodes_has_no_groups() -> None:
    model = pc.ThermalModel("only geometry")
    model.gmm.add(panel("strut", 100))
    assert flows.default_groups(model) == {}
    with pytest.raises(ValueError, match="A: the model has no node 1"):
        flows.evaluate(model, {"A": 1})


def test_the_default_groups_of_a_network_are_its_submodels() -> None:
    model = submodels.repeated_numbers()
    assert flows.default_groups(model) == {
        "panel": ["panel:1", "panel:2", "panel:9"],
        "box": ["box:1", "box:2", "box:9"],
        "node 9": ["9"],
    }
