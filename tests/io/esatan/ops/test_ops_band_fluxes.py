"""Heat flows between node bands: FLUXL, FLUXR, FLUXT (own numbers)."""

from __future__ import annotations

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import ThermalModelView, default_library

from .blocks import run_block

TABS = 273.15
SIGMA = 5.6686e-8
#: Deck temperatures in degrees Celsius, defined out of order; the internal
#: numbers follow the user numbers: 10 -> 1, 20 -> 2, 30 -> 3, 40 -> 4.
DECK_T = {30: 40.0, 10: 20.0, 40: 10.0, 20: 60.0}
GL = {(10, 20): 0.5, (20, 30): 0.25, (30, 40): 0.1, (20, 40): 0.2}
GR = {(10, 30): 0.1, (20, 40): 0.4}


@pytest.fixture
def model() -> ThermalModel:
    tm = ThermalModel("bands")
    for number, celsius in DECK_T.items():
        node = pcc.tmm.Node(number)
        node.T = celsius + TABS
        tm.tmm.add_node(node)
    for (a, b), value in GL.items():
        tm.tmm.add_conductive_coupling(a, b, value)
    for (a, b), value in GR.items():
        tm.tmm.add_radiative_coupling(a, b, value)
    tm.tmm.parameters.add_parameter("Q", -7.0)
    return tm


def _flow(model: ThermalModel, call: str) -> tuple[float, set[str]]:
    diagnostics = DiagnosticCollector()
    view = ThermalModelView(model, temperature_offset=TABS)
    run_block(view, f"Q = {call}", library=default_library(), diagnostics=diagnostics)
    flow = model.tmm.parameters.get_parameter("Q")
    assert isinstance(flow, float)
    return flow, diagnostics.codes()


def _expected(first: set[int], second: set[int], kinds: tuple[str, ...]) -> float:
    total = 0.0
    for kind in kinds:
        for (a, b), value in (GL if kind == "GL" else GR).items():
            for i, j in ((a, b), (b, a)):
                if i in first and j in second:
                    if kind == "GL":
                        total += value * (DECK_T[j] - DECK_T[i])
                    else:
                        total += value * SIGMA * ((DECK_T[j] + TABS) ** 4 - (DECK_T[i] + TABS) ** 4)
    return total


@pytest.mark.parametrize(
    ("call", "first", "second", "kinds"),
    [
        ("FLUXL(D10, D20, D30, D40)", {10, 20}, {30, 40}, ("GL",)),
        ("FLUXR(D10, D20, D30, D40)", {10, 20}, {30, 40}, ("GR",)),
        ("FLUXT(D10, D20, D30, D40)", {10, 20}, {30, 40}, ("GL", "GR")),
        ("FLUXL(D30, D40, D10, D20)", {30, 40}, {10, 20}, ("GL",)),
        ("FLUXT(1, 1, 3, 4)", {10}, {30, 40}, ("GL", "GR")),
        ("FLUXL(D20, D30, D40, D40)", {20, 30}, {40}, ("GL",)),
    ],
)
def test_flow_into_the_first_band(
    model: ThermalModel, call: str, first: set[int], second: set[int], kinds: tuple[str, ...]
) -> None:
    flow, codes = _flow(model, call)
    assert flow == pytest.approx(_expected(first, second, kinds), rel=1e-14)
    assert flow != 0.0
    assert not codes


def test_a_band_given_high_to_low_holds_no_node(model: ThermalModel) -> None:
    assert _flow(model, "FLUXL(D20, D10, D30, D40)") == (0.0, set())


def test_bands_that_share_a_node_give_zero_with_a_warning(model: ThermalModel) -> None:
    assert _flow(model, "FLUXL(D10, D30, D20, D40)") == (0.0, {"OPS_OVERLAPPING_BANDS"})


def test_the_band_routines_are_in_the_default_library() -> None:
    assert {"FLUXL", "FLUXR", "FLUXT"} <= set(default_library().names())
