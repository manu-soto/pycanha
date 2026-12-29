"""pycanha.tmm.keys: nodes of submodels by key."""

from __future__ import annotations

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha.tmm import keys

from ..submodels import key, repeated_numbers


def _model() -> tuple[pcc.tmm.ThermalMathematicalModel, int]:
    """Node 1 of ROOT and nodes 1, 2 of submodel "panel", joined by conductors."""
    model = pcc.tmm.ThermalMathematicalModel("keys")
    panel = model.add_submodel("panel")
    model.add_node(1)
    model.nodes.set_T(1, 290.0)
    model.nodes.set_C(1, 5.0)
    for number in (1, 2):
        node = pcc.tmm.Node(number)
        node.T = 300.0 + number
        node.C = 10.0
        model.add_node(node, submodel=panel)
    model.conductive_couplings.add_coupling(1, 2, 0.5, submodel_1=panel, submodel_2=panel)
    model.conductive_couplings.add_coupling(1, 1, 0.25, submodel_1=keys.ROOT, submodel_2=panel)
    return model, panel


def test_a_root_key_is_the_node_number() -> None:
    assert keys.key(12) == 12
    assert keys.split(12) == (12, keys.ROOT)


def test_keys_name_the_same_number_in_two_submodels() -> None:
    model, panel = _model()
    found = keys.keys(model)
    assert len(found) == 3
    assert 1 in found
    assert keys.key(1, panel) in found
    assert keys.split(keys.key(2, panel)) == (2, panel)
    assert keys.get(model, "T", 1) == pytest.approx(290.0)
    assert keys.get(model, "T", keys.key(1, panel)) == pytest.approx(301.0)
    assert keys.set_value(model, "T", keys.key(2, panel), 350.0)
    assert model.nodes.get_T(2, submodel=panel) == pytest.approx(350.0)
    assert keys.is_node(model, keys.key(2, panel))
    assert not keys.is_node(model, keys.key(3, panel))


def test_labels_and_parse() -> None:
    model, panel = _model()
    assert keys.label(model, keys.key(2, panel)) == "panel:2"
    assert keys.label(model, 1) == "1"
    assert keys.parse(model, "PANEL:2") == keys.key(2, panel)
    assert keys.parse(model, "1") == 1
    assert keys.parse(model, "wing:1") is None


def test_coupling_keys() -> None:
    model, panel = _model()
    first, second, values = keys.coupling_keys(model.conductive_couplings)
    pairs = {
        frozenset((int(a), int(b))): float(v) for a, b, v in zip(first, second, values, strict=True)
    }
    assert pairs[frozenset((keys.key(1, panel), keys.key(2, panel)))] == pytest.approx(0.5)
    assert pairs[frozenset((1, keys.key(1, panel)))] == pytest.approx(0.25)


def test_coupling_values_come_in_the_order_of_the_coupling_keys() -> None:
    """With conductors of the three kinds (between two diffusive nodes, to a boundary one,
    between two boundary ones), put in one at a time and in another order."""
    model, panel = _model()
    for number in (7, 8):
        node = pcc.tmm.Node(number)
        node.type = pcc.tmm.NodeType.BOUNDARY
        model.add_node(node)
    couplings = model.conductive_couplings
    couplings.add_coupling(8, 7, 0.125)
    couplings.add_coupling(8, 2, 4.0, submodel_1=keys.ROOT, submodel_2=panel)
    couplings.add_coupling(1, 7, 2.0)

    def check(expected: set[float]) -> None:
        values = keys.coupling_values(couplings)
        assert values.tolist() == keys.coupling_keys(couplings)[2].tolist()
        assert set(values.tolist()) == expected

    check({0.5, 0.25, 0.125, 4.0, 2.0})
    couplings.set_coupling_value(1, 7, 3.0)
    check({0.5, 0.25, 0.125, 4.0, 3.0})
    model.nodes.set_type(1, pcc.tmm.NodeType.BOUNDARY)
    check({0.5, 0.25, 0.125, 4.0, 3.0})
    assert keys.coupling_values(model.radiative_couplings).tolist() == []


def test_columns_of_a_transient_output() -> None:
    model, _panel = _model()
    solver = pcc.solvers.transient.CrankNicolson(model)
    settings = pcc.solvers.Settings()
    settings.tolerance = 1e-8
    settings.max_iterations = 100
    solver.set_settings(settings)
    solver.set_simulation_time(0.0, 100.0, 10.0, 50.0)
    solver.initialize()
    solver.solve()
    output = solver.output_model
    columns = keys.columns(output)
    assert sorted(columns.tolist()) == sorted(keys.keys(model))
    labels = keys.column_labels(output)
    assert sorted(labels) == ["1", "panel:1", "panel:2"]
    values = np.asarray(output.T.values)
    assert values.shape[1] == len(columns)


def test_columns_without_submodels_are_the_numbers() -> None:
    data = pcc.tmm.DataModel([4, 7])
    assert keys.columns(data).tolist() == [4, 7]
    assert keys.column_labels(data) == ["4", "7"]


def test_many_nodes_in_one_call() -> None:
    model = repeated_numbers()
    tmm = model.tmm
    wanted = [key(model, "box", 2), 1, key(model, "panel", 1), 77, key(model, "box", 5)]
    temperature = pcc.tmm.NodeAttribute.T
    np.testing.assert_array_equal(
        keys.get_values(model, temperature, wanted), [332.0, 291.0, 311.0, np.nan, np.nan]
    )
    keys.set_values(model, temperature, wanted[:3], [1.0, 2.0, 3.0])
    assert keys.get(tmm, "T", key(model, "box", 2)) == 1.0
    assert keys.get(tmm, "T", 1) == 2.0
    assert keys.get(tmm, "T", key(model, "panel", 1)) == 3.0
    assert keys.get(tmm, "T", key(model, "box", 1)) == 331.0


def test_arrays_of_keys_split_as_one_key_does() -> None:
    last = pcc.tmm.MAX_SUBMODEL_ID
    pairs = [(12, 0), (-3, 0), (12, 1), (-3, 1), (pcc.tmm.MAX_NODE_NUM, last), (0, last)]
    pairs.append((pcc.tmm.MIN_NODE_NUM, 1))
    numbers, submodels = keys.split_arrays([keys.key(n, s) for n, s in pairs])
    assert list(zip(numbers.tolist(), submodels.tolist(), strict=True)) == pairs


def test_diffusive_nodes_come_in_internal_order() -> None:
    model = repeated_numbers(("panel",))
    panel = [key(model, "panel", n) for n in (1, 2)]
    assert keys.diffusive(model) == [1, 2, *panel]
    assert keys.keys(model) == [1, 2, *panel, 9, key(model, "panel", 9)]


def test_label_of_a_submodel_the_model_lacks() -> None:
    assert keys.label(repeated_numbers(), keys.key(12, 7)) == "#7:12"


def test_split_arrays_do_not_share_the_memory_of_the_keys() -> None:
    given = np.array([4, 1, 9], dtype=np.int64)
    numbers, submodels = keys.split_arrays(given)
    assert (numbers.dtype, submodels.dtype) == (np.int64, np.uint16)
    assert submodels.tolist() == [keys.ROOT] * 3
    numbers[0] = 7
    assert given.tolist() == [4, 1, 9]
    assert [len(part) for part in keys.split_arrays([])] == [0, 0]
