"""What a block reads back from the model is the deck's value, in the deck's type."""

from __future__ import annotations

import numpy as np
import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.ops import (
    OpsRuntimeError,
    OpsUnsupportedError,
    ThermalModelView,
    default_library,
)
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


def test_a_real_constant_held_as_a_whole_number_does_not_lose_decimals(
    model: ThermalModel,
) -> None:
    parameters = model.tmm.parameters
    parameters.add_parameter("LOAD", 5)
    view = _view(model, types={"LOAD": FType.DOUBLE})
    run_block(view, "LOAD = LOAD + 1.0D0")
    assert parameters.get_parameter("LOAD") == 6
    with pytest.raises(OpsRuntimeError, match=r"LOAD = 2\.7: .* DOUBLE constant LOAD"):
        run_block(view, "LOAD = 2.7D0")
    assert parameters.get_parameter("LOAD") == 6


def test_a_model_array_element_converts_what_it_is_given(model: ThermalModel) -> None:
    """As a Fortran assignment does: 0.1 is single precision, 2.7 becomes 2."""
    table = FArray("VALS", FType.DOUBLE, [(1, 3)], [1.0, 2.0, 3.0])
    counts = FArray("COUNTS", FType.INTEGER, [(1, 2)], [1, 2])
    view = _view(model, arrays={"VALS": table, "COUNTS": counts})
    run_block(view, "VALS(1) = 0.1D0", "VALS(2) = 0.1", "VALS(3) = 4")
    run_block(view, "COUNTS(1) = 2.7", "COUNTS(2) = -2.7D0")
    assert table.values == [0.1, 0.10000000149011612, 4.0]
    assert counts.values == [2, -2]


def test_the_manuals_thermostat_with_an_untyped_constant(model: ThermalModel) -> None:
    statement = "CALL THRMST(T4, 25.0D0, 15.0D0, STATE)"
    with pytest.raises(OpsUnsupportedError):  # a REAL STATE for the INTEGER argument
        run_block(_view(model), statement, library=default_library())
    run_block(_view(model, types={"STATE": FType.INTEGER}), statement, library=default_library())
    assert model.tmm.parameters.get_parameter("STATE") == 1.0


def test_a_real_literal_factor_is_single_precision(model: ThermalModel) -> None:
    # INTRP1 below the table gives its first value, 700; the REAL literal 0.4
    # is single precision, so the product is 700 times REAL(0.4), not 280.
    spht = FArray("SPHT", FType.DOUBLE, [(1, 2), (1, 2)], [-50.0, 700.0, 100.0, 1000.0])
    view = _view(model, arrays={"SPHT": spht})
    run_block(view, "C2 = INTRP1(-60.0D0, SPHT, 1) * 0.4", library=default_library())
    assert model.tmm.nodes.get_C(2) == 700.0 * float(np.float32(0.4))


def test_a_real_argument_for_a_double_parameter_is_refused(model: ThermalModel) -> None:
    # The compiled program would read the REAL 20.0 as a double precision
    # value: another number than 20, so the call is refused by name.
    pairs = FArray("HT", FType.DOUBLE, [(1, 2), (1, 3)], [-100.0, 0.2, 0.0, 0.5, 100.0, 0.9])
    view = _view(model, arrays={"HT": pairs})
    with pytest.raises(OpsUnsupportedError):
        run_block(view, "QI4 = INTRP1(20.0, HT, 1)", library=default_library())


def test_labels_are_read_when_the_view_has_them(model: ThermalModel) -> None:
    model.tmm.parameters.add_parameter("NAME", "        ")
    run_block(_view(model, labels={2: "PANEL B"}), "NAME = L2")
    assert model.tmm.parameters.get_parameter("NAME") == "PANEL B "
    with pytest.raises(OpsUnsupportedError):
        run_block(_view(model), "NAME = L2")
