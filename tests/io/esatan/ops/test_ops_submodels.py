"""Operations blocks on a model whose nodes are in pycanha-core submodels."""

from __future__ import annotations

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.ops import OpsRuntimeError
from pycanha.io.esatan.ops.entities import ThermalModelView
from pycanha.tmm import keys

from .blocks import run_block


def _id(tmm: pcc.tmm.ThermalMathematicalModel, name: str) -> int:
    submodel = tmm.submodel_id(name)
    assert submodel is not None
    return submodel


@pytest.fixture
def model() -> ThermalModel:
    """Node 1 in ROOT, nodes 1 and 2 in submodels panel and box (the same numbers)."""
    tm = ThermalModel("ops_submodels")
    tmm = tm.tmm
    tmm.add_node(pcc.tmm.Node(1))
    tmm.nodes.set_T(1, 250.0)
    for name, base in (("panel", 300.0), ("box", 280.0)):
        submodel = tmm.add_submodel(name)
        for number in (1, 2):
            node = pcc.tmm.Node(number)
            node.T = base + number
            node.C = 4.0
            tmm.add_node(node, submodel=submodel)
    panel, box = _id(tmm, "panel"), _id(tmm, "box")
    tmm.conductive_couplings.add_coupling(1, 1, 0.5, submodel_1=panel, submodel_2=box)
    tmm.conductive_couplings.add_coupling(2, 1, 0.25, submodel_1=panel, submodel_2=0)
    return tm


def test_entities_of_submodel_nodes(model: ThermalModel) -> None:
    view = ThermalModelView(model)
    run_block(view, "QI:panel:1 = T:panel:2 - T:box:2", "QI1 = T1", "C:box:2 = C:box:1 * 2")
    tmm = model.tmm
    panel, box = _id(tmm, "panel"), _id(tmm, "box")
    assert tmm.nodes.get_qi(1, submodel=panel) == pytest.approx(302.0 - 282.0)
    assert tmm.nodes.get_qi(1) == pytest.approx(250.0)
    assert tmm.nodes.get_C(2, submodel=box) == pytest.approx(8.0)


def test_conductors_between_submodels(model: ThermalModel) -> None:
    run_block(
        ThermalModelView(model),
        "GL(box:1, panel:1) = GL(panel:1, box:1) * 3",
        "GL(1, panel:2) = 0.75D0",
    )
    tmm = model.tmm
    panel, box = _id(tmm, "panel"), _id(tmm, "box")
    conductive = tmm.conductive_couplings
    assert conductive.get_coupling_value(1, 1, submodel_1=panel, submodel_2=box) == pytest.approx(
        1.5
    )
    assert conductive.get_coupling_value(2, 1, submodel_1=panel, submodel_2=0) == pytest.approx(
        0.75
    )


def test_a_parallel_conductor_of_submodel_nodes_by_sequence(model: ThermalModel) -> None:
    """GL(panel:1, box:1) defined twice (0.2 + 0.3 = 0.5): the second set alone, the sum held."""
    view = ThermalModelView(model, conductor_parts={("GL", "box:1", "panel:1"): [0.2, 0.3]})
    run_block(view, "GL(panel:1, box:1, 2) = 0.4D0")
    tmm = model.tmm
    panel, box = _id(tmm, "panel"), _id(tmm, "box")
    assert tmm.conductive_couplings.get_coupling_value(
        1, 1, submodel_1=panel, submodel_2=box
    ) == pytest.approx(0.6)
    with pytest.raises(OpsRuntimeError, match=r"GL\(panel:1, box:1, 3\): the pair has 2"):
        run_block(view, "GL(panel:1, box:1, 3) = 1.0D0")


def test_nodes_are_held_by_key(model: ThermalModel) -> None:
    view = ThermalModelView(model, labels={1: "ROOT_ONE", "panel:2": "PANEL_TWO"})
    tmm = model.tmm
    panel = _id(tmm, "panel")
    assert panel is not None
    numbers = view.node_numbers()
    assert numbers[0] == 1
    assert keys.key(2, panel) in numbers
    assert view.node_label(keys.key(2, panel)) == "PANEL_TWO"
    run_block(view, "QR:panel:2 = 1.0D0")
    assert view.node_status(keys.key(2, panel)) == "D"
    with pytest.raises(OpsRuntimeError, match="no such submodel"):
        run_block(view, "QI:wing:1 = 1.0D0")
    with pytest.raises(OpsRuntimeError, match=r"panel:7 does not exist"):
        run_block(view, "QI:panel:7 = 1.0D0")
