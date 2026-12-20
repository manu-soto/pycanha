"""pycanha.tmm.keys: nodes of submodels by key."""

from __future__ import annotations

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha.tmm import keys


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
        model.add_node(node, panel)
    model.conductive_couplings.add_coupling(1, 2, 0.5, panel, panel)
    model.conductive_couplings.add_coupling(1, 1, 0.25, keys.ROOT, panel)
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
    assert model.nodes.get_T(2, panel) == pytest.approx(350.0)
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
