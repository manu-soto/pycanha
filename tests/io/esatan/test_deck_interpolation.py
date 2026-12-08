"""Interpolation calls of .d expressions become calls of the model's tables."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pytest

import pycanha as pc
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

TABS = 273.15
_ARRAYS = (
    "$ARRAYS\n$REAL\nCX(2, 2) = 0.0, 1.0, 100.0, 2.0;\n"
    "KX(2, 2)[K, .] = 273.15, 1.0, 373.15, 2.0;\n"
    "$TABLE\nHT(X)\n0.0, 10.0,\n100.0, 30.0;\n"
    "H2(X, Y)\nY = 0.0, 10.0,\nX = 0.0, 1.0, 2.0,\nX = 100.0, 3.0, 6.0;\n"
)
_NODES = "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nD2 = 'b', T = 40.0, C = 1.0;\n"


def _read(
    tmp_path: Path,
    nodes: str,
    conductors: str,
    constants: str = "",
    *,
    argument_mismatch: Literal["refuse", "convert"] = "refuse",
) -> tuple[pc.ThermalModel, dict[str, int]]:
    deck = tmp_path / "interp.d"
    deck.write_text(
        f"$MODEL INTERP\n{nodes}$CONDUCTORS\n{conductors}{constants}{_ARRAYS}$ENDMODEL INTERP\n",
        encoding="utf-8",
    )
    tm = pc.ThermalModel("interp")
    reader = ESATANReader(tm, argument_mismatch=argument_mismatch)
    return tm, reader.parse_analysis_file(deck).counts()


def _gl(tm: pc.ThermalModel, n1: int, n2: int) -> float:
    return float(tm.tmm.conductive_couplings.get_coupling_value(n1, n2))


def _at(tm: pc.ThermalModel, **celsius: float) -> None:
    """Set node temperatures (``t1=...``) in degC and evaluate the formulas again."""
    for key, value in celsius.items():
        tm.tmm.nodes.set_T(int(key[1:]), value + TABS)
    tm.tmm.formulas.apply_formulas()


def test_intrp1_follows_the_temperature(tmp_path: Path) -> None:
    tm, counts = _read(tmp_path, _NODES, "GL(1, 2) = INTRP1(T1, CX, 1) * 0.5;\n")
    assert _gl(tm, 1, 2) == pytest.approx(0.5 * 1.2)
    _at(tm, t1=50.0)
    assert _gl(tm, 1, 2) == pytest.approx(0.5 * 1.5)
    # Outside the data, the nearest value.
    _at(tm, t1=250.0)
    assert _gl(tm, 1, 2) == pytest.approx(0.5 * 2.0)
    _at(tm, t1=-30.0)
    assert _gl(tm, 1, 2) == pytest.approx(0.5 * 1.0)
    assert "DECK_FORMULA_NOT_BUILT" not in counts


def test_a_kelvin_array_and_a_table_of_one_variable(tmp_path: Path) -> None:
    tm, _counts = _read(
        tmp_path, _NODES, "GL(1, 2) = INTRP1(T1, KX, 1);\nGR(1, 2) = INTRP1(T2, HT, 1);\n"
    )
    # KX is given in kelvin: 20 degC is a fifth of the way.
    assert _gl(tm, 1, 2) == pytest.approx(1.2)
    assert tm.tmm.radiative_couplings.get_coupling_value(1, 2) == pytest.approx(18.0)


def test_nodfn1_capacitance_and_cndfn1_at_the_mean(tmp_path: Path) -> None:
    nodes = (
        "$NODES\nD1 = 'a', T = 20.0, C = NODFN1(T1, HT, 1) * 2.0;\nD2 = 'b', T = 40.0, C = 1.0;\n"
    )
    tm, _counts = _read(tmp_path, nodes, "GL(1, 2) = CNDFN1(T1, T2, CX, 1);\n")
    assert tm.tmm.nodes.get_C(1) == pytest.approx(2.0 * 14.0)
    assert _gl(tm, 1, 2) == pytest.approx(1.3)
    _at(tm, t1=60.0, t2=80.0)
    assert tm.tmm.nodes.get_C(1) == pytest.approx(2.0 * 22.0)
    assert _gl(tm, 1, 2) == pytest.approx(1.7)


def test_intrp2_is_bilinear_on_the_grid(tmp_path: Path) -> None:
    tm, counts = _read(tmp_path, _NODES, "GL(1, 2) = INTRP2(T1, T2 - 35.0, H2, 1);\n")

    def bilinear(x: float, y: float) -> float:
        x, y = min(max(x, 0.0), 100.0), min(max(y, 0.0), 10.0)
        low = 1.0 + (3.0 - 1.0) * x / 100.0
        high = 2.0 + (6.0 - 2.0) * x / 100.0
        return low + (high - low) * y / 10.0

    # First argument on the first variable (X), the second on Y.
    assert _gl(tm, 1, 2) == pytest.approx(bilinear(20.0, 5.0))
    for t1, t2 in ((70.0, 42.5), (-10.0, 39.0), (120.0, 60.0), (55.0, 20.0)):
        _at(tm, t1=t1, t2=t2)
        assert _gl(tm, 1, 2) == pytest.approx(bilinear(t1, t2 - 35.0))
    assert "DECK_FORMULA_NOT_BUILT" not in counts


_CONSTANTS = "$CONSTANTS\n$INTEGER\nNI = 20;\n$REAL\nXR = 20.0;\n"


@pytest.mark.parametrize(
    ("argument", "refused"),
    [
        ("20.0", True),  # REAL: single precision
        ("2.0E1", True),
        ("20", True),  # INTEGER
        ("NI", True),  # an INTEGER constant
        ("NI * 2.0", True),  # INTEGER times REAL: REAL
        ("20.0D0", False),  # double precision
        ("XR", False),  # a REAL constant is double precision
        ("XL", False),  # a REAL local too: substituted as a double precision literal
        ("2.0 * 10.0", True),  # literals only, single precision
        ("NL", True),  # an INTEGER local: an integer literal
        ("T1 + 0.0", False),  # a temperature makes it double precision
        ("INTRP1(T1, CX, 1) * 10.0", False),  # the function's value is double precision
    ],
)
def test_a_value_of_another_type_is_refused(tmp_path: Path, argument: str, refused: bool) -> None:
    nodes = "$LOCALS\n$REAL\nXL = 20.0;\n$INTEGER\nNL = 20;\n" + _NODES
    tm, counts = _read(tmp_path, nodes, f"GL(1, 2) = INTRP1({argument}, HT, 1);\n", _CONSTANTS)
    assert ("DECK_UNSUPPORTED_ARGUMENT" in counts) == refused
    assert (_gl(tm, 1, 2) == 0.0) == refused


def test_a_node_entity_is_refused_too_and_strict_raises(tmp_path: Path) -> None:
    nodes = "$NODES\nD1 = 'a', T = 20.0, C = INTRP1(20.0, HT, 1);\nD2 = 'b', T = 40.0;\n"
    tm, counts = _read(tmp_path, nodes, "GL(1, 2) = 1.0;\n")
    assert counts["DECK_UNSUPPORTED_ARGUMENT"] == 1
    assert tm.tmm.nodes.get_C(1) == 0.0
    deck = tmp_path / "interp.d"
    with pytest.raises(EsatanParseError, match=r"INTRP1 is passed 20.0"):
        ESATANReader(pc.ThermalModel("strict"), strict=True).parse_analysis_file(deck)


def test_converted_on_request(tmp_path: Path) -> None:
    tm, counts = _read(
        tmp_path, _NODES, "GL(1, 2) = INTRP1(20.0, CX, 1);\n", argument_mismatch="convert"
    )
    assert counts["DECK_ARGUMENT_CONVERTED"] == 1
    assert "DECK_UNSUPPORTED_ARGUMENT" not in counts
    assert _gl(tm, 1, 2) == pytest.approx(1.2)


def test_an_unknown_policy_is_refused() -> None:
    with pytest.raises(ValueError, match="argument_mismatch"):
        ESATANReader(pc.ThermalModel("x"), argument_mismatch="ignore")  # type: ignore[arg-type]


def test_an_order_out_of_range_is_taken_as_the_nearest(tmp_path: Path) -> None:
    tm, counts = _read(tmp_path, _NODES, "GL(1, 2) = INTRP1(T1, CX, 3);\n")
    assert counts["DECK_INTERPOLATION_ORDER"] == 1
    assert _gl(tm, 1, 2) == pytest.approx(1.2)


@pytest.mark.parametrize(
    "conductor",
    [
        "GL(1, 2) = INTRP1(T1, CX, 0);",
        "GL(1, 2) = INTRP1(T1, NOPE, 1);",
        "GL(1, 2) = INTRP1(T1, H2, 1);",
        "GL(1, 2) = INTRP2(T1, T2, HT, 1);",
        "GL(1, 2) = INTRP1(T1, CX);",
    ],
)
def test_what_is_not_read_is_named(tmp_path: Path, conductor: str) -> None:
    tm, counts = _read(tmp_path, _NODES, conductor + "\n")
    assert counts["DECK_FORMULA_NOT_BUILT"] == 1
    assert _gl(tm, 1, 2) == 0.0


def test_one_table_for_every_call_of_an_array(tmp_path: Path) -> None:
    tm, _counts = _read(
        tmp_path,
        _NODES,
        "GL(1, 2) = INTRP1(T1, CX, 1);\nGR(1, 2) = INTRP1(T2, CX, 1) * 0.1;\n",
    )
    names = [name.upper() for name in tm.tmm.parameters.table_names()]
    assert names.count("CX") == 1
    assert tm.tmm.radiative_couplings.get_coupling_value(1, 2) == pytest.approx(0.14)


def test_the_shorthands_and_the_table_mean(tmp_path: Path) -> None:
    nodes = (
        "$NODES\nD1 = 'a', T = 20.0, C = NODFNC(1, HT, 1) * 2.0;\n"
        "D2 = 'b', T = 40.0, C = 1.0;\nD3 = 'c', T = -50.0, C = 1.0;\n"
    )
    conductors = (
        "GL(1, 2) = CNDFNC(1, CX, 1);\nGL(2, 3) = CNDFNC(3, CX) * 2.0;\n"
        "GR(1, 3) = CNDFN3(T1, T3, HT);\n"
    )
    tm, counts = _read(tmp_path, nodes, conductors)
    assert "DECK_FORMULA_NOT_BUILT" not in counts
    assert tm.tmm.nodes.get_C(1) == pytest.approx(2.0 * 14.0)
    assert _gl(tm, 1, 2) == pytest.approx(1.3)
    # The mean between the two temperatures, the end value below the data:
    # CX from -50 to 40 degC is (50 * 1.0 + 40 * 1.2) / 90, HT from -50 to 20
    # (either order) is (50 * 10.0 + 20 * 12.0) / 70.
    assert _gl(tm, 2, 3) == pytest.approx(2.0 * 98.0 / 90.0, rel=1e-12)
    gr = tm.tmm.radiative_couplings.get_coupling_value(1, 3)
    assert gr == pytest.approx(740.0 / 70.0, rel=1e-12)
    _at(tm, t2=60.0, t3=80.0)
    assert _gl(tm, 2, 3) == pytest.approx(2.0 * 1.7, rel=1e-9)


@pytest.mark.parametrize(
    ("node", "conductor"),
    [
        ("C = NODFNC(2, MYFUN);", "GL(1, 2) = 1.0;"),
        ("C = 1.0;", "GL(1, 2) = CNDFNC(4, CX);"),
        ("C = 1.0;", "GR(1, 2) = CNDFNC(1, CX, 1);"),
        ("C = CNDFNC(1, CX, 1);", "GL(1, 2) = 1.0;"),
        ("C = 1.0;", "GL(1, 2) = NODFNC(1, CX, 1);"),
    ],
)
def test_other_shorthands_are_named(tmp_path: Path, node: str, conductor: str) -> None:
    nodes = f"$NODES\nD1 = 'a', T = 20.0, {node}\nD2 = 'b', T = 40.0, C = 1.0;\n"
    _tm, counts = _read(tmp_path, nodes, conductor + "\n")
    assert counts["DECK_FORMULA_NOT_BUILT"] == 1
