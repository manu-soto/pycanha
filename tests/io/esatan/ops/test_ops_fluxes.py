"""Heat flows between node groups: FLUXGL, FLUXGR, FLUXGT (own numbers)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.ops import OpsUnsupportedError, ThermalModelView, default_library

from .blocks import Constants, run_block

if TYPE_CHECKING:
    from pycanha.io.esatan.ops.ftypes import Value

TABS = 273.15
#: Deck temperatures in degrees Celsius; the model holds kelvin.
DECK_T = {1: 20.0, 2: 60.0, 3: -40.0}


@pytest.fixture
def model() -> ThermalModel:
    tm = ThermalModel("flows")
    for number, celsius in DECK_T.items():
        node = pcc.tmm.Node(number)
        node.T = celsius + TABS
        tm.tmm.add_node(node)
    tm.tmm.add_conductive_coupling(1, 2, 0.5)
    tm.tmm.add_conductive_coupling(3, 2, 0.25)
    tm.tmm.add_radiative_coupling(1, 3, 0.1)
    tm.tmm.parameters.add_parameter("Q", 0.0)
    return tm


def _flow(model: ThermalModel, call: str, control: dict[str, Value] | None = None) -> float:
    view = ThermalModelView(model, temperature_offset=TABS, control=control)
    run_block(view, f"Q = {call}", library=default_library())
    flow = model.tmm.parameters.get_parameter("Q")
    assert isinstance(flow, float)
    return flow


def _radiative(sigma: float, tabs: float) -> float:
    return 0.1 * sigma * ((DECK_T[3] + tabs) ** 4 - (DECK_T[1] + tabs) ** 4)


def test_linear_flow_into_the_first_group(model: ThermalModel) -> None:
    into_1 = 0.5 * (DECK_T[2] - DECK_T[1])
    assert _flow(model, "FLUXGL('#1', CURRENT, '#2-3', CURRENT)") == into_1
    # A blank second group is the rest of the model.
    assert _flow(model, "FLUXGL('#1', CURRENT, ' ', CURRENT)") == into_1
    assert _flow(model, "FLUXGL('#2', CURRENT, ' ', CURRENT)") == pytest.approx(
        0.5 * (DECK_T[1] - DECK_T[2]) + 0.25 * (DECK_T[3] - DECK_T[2])
    )
    # Inside one group the flows cancel.
    assert _flow(model, "FLUXGL(' ', CURRENT, ' ', CURRENT)") == 0.0


def test_radiative_flow_uses_absolute_temperatures_and_stefan(model: ThermalModel) -> None:
    call = "FLUXGR('#1', CURRENT, '#3', CURRENT)"
    assert _flow(model, call) == pytest.approx(_radiative(5.6686e-8, TABS), rel=1e-12)
    control: dict[str, Value] = {"STEFAN": 5.670374419e-8, "TABS": 273.0}
    assert _flow(model, call, control) == pytest.approx(
        _radiative(5.670374419e-8, 273.0), rel=1e-12
    )


def test_total_flow_is_linear_plus_radiative(model: ThermalModel) -> None:
    total = _flow(model, "FLUXGT('#1', CURRENT, ' ', ONLY)")
    assert total == pytest.approx(0.5 * (DECK_T[2] - DECK_T[1]) + _radiative(5.6686e-8, TABS))


def test_a_view_without_a_network_is_refused() -> None:
    with pytest.raises(OpsUnsupportedError) as caught:
        run_block(
            Constants(Q=0.0), "Q = FLUXGL('#1', CURRENT, ' ', CURRENT)", library=default_library()
        )
    assert caught.value.construct == "heat flows without a network"
