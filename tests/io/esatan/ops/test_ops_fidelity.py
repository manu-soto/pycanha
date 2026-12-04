"""What a block reads back from the model is the deck's value, in the deck's type."""

from __future__ import annotations

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.ops import OpsUnsupportedError, ThermalModelView
from pycanha.io.esatan.ops.ftypes import FType
from pycanha.io.esatan.ops.storage import FArray

from .blocks import run_block

TABS = 273.15
DECK_T = {1: 25.3, 2: 0.1, 4: 10.0}


@pytest.fixture
def model() -> ThermalModel:
    """Temperatures held in kelvin, as a reader converting a Celsius deck stores them."""
    tm = ThermalModel("fidelity")
    for number, celsius in DECK_T.items():
        node = pcc.tmm.Node(number)
        node.T = celsius + TABS
        tm.tmm.add_node(node)
    # An untyped constant `STATE = 0;` stored as REAL, as the reader does today.
    tm.tmm.parameters.add_parameter("STATE", 0.0)
    return tm


def _view(model: ThermalModel, **options: object) -> ThermalModelView:
    return ThermalModelView(model, temperature_offset=TABS, **options)  # type: ignore[arg-type]


def test_deck_temperatures_read_back_exactly(model: ThermalModel) -> None:
    nodes = model.tmm.nodes
    run_block(_view(model), "IF (T1 .EQ. 25.3D0) QI1 = 1.0D0")
    assert nodes.get_qi(1) == 0.0  # 25.3 + 273.15 - 273.15 is not 25.3
    view = _view(model, deck_temperatures=DECK_T)
    run_block(view, "IF (T1 .EQ. 25.3D0) QI1 = 1.0D0", "QI2 = T2")
    assert (nodes.get_qi(1), nodes.get_qi(2)) == (1.0, 0.1)


def test_a_temperature_a_block_writes_reads_back_exactly(model: ThermalModel) -> None:
    view = _view(model)
    run_block(view, "T4 = 0.1D0", "QI4 = T4")
    assert model.tmm.nodes.get_qi(4) == 0.1
    assert model.tmm.nodes.get_T(4) == 0.1 + TABS


def test_a_temperature_changed_by_the_solver_is_read_from_the_model(model: ThermalModel) -> None:
    view = _view(model, deck_temperatures=DECK_T)
    model.tmm.nodes.set_T(1, 300.0)
    run_block(view, "QI1 = T1")
    assert model.tmm.nodes.get_qi(1) == 300.0 - TABS


def test_a_constant_takes_its_declared_type(model: ThermalModel) -> None:
    parameters = model.tmm.parameters
    run_block(_view(model), "STATE = 2.7D0")
    assert parameters.get_parameter("STATE") == 2.7
    run_block(_view(model, types={"STATE": FType.INTEGER}), "STATE = 2.7D0")
    assert parameters.get_parameter("STATE") == 2.0


def test_a_model_array_element_takes_only_its_own_type(model: ThermalModel) -> None:
    table = FArray("VALS", FType.DOUBLE, [(1, 2)], [1.0, 2.0])
    view = _view(model, arrays={"VALS": table})
    with pytest.raises(OpsUnsupportedError) as caught:
        run_block(view, "VALS(1) = 0.1")
    assert caught.value.construct == "REAL value assigned to a DOUBLE PRECISION model array"
    run_block(
        view, "VALS(1) = 0.1D0", "DOUBLE PRECISION LOC(2)", "LOC(1) = 0.1", "VALS(2) = LOC(1)"
    )
    assert table.values == [0.1, 0.10000000149011612]
