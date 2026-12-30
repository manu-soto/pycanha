"""Definitions ESATAN-TMS refuses, or that a model cannot hold twice, are reported."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path


def _read(tmp_path: Path, body: str) -> tuple[pc.ThermalModel, dict[str, int]]:
    deck = tmp_path / "refused.d"
    deck.write_text(f"$MODEL REFUSED\n{body}$ENDMODEL REFUSED\n", encoding="utf-8")
    tm = pc.ThermalModel("refused")
    return tm, ESATANReader(tm).parse_analysis_file(deck).counts()


def test_a_node_defined_twice_keeps_the_first(tmp_path: Path) -> None:
    tm, counts = _read(
        tmp_path,
        "$NODES\nD1 = 'first', T = 20.0, C = 1.0;\nD1 = 'second', T = 50.0, C = 9.0;\n"
        "X2 = 'off', T = 0.0;\nD2 = 'on', T = 0.0;\n",
    )
    assert tm.tmm.nodes.get_C(1) == pytest.approx(1.0)
    assert not tm.tmm.nodes.is_node(2)
    assert counts["DECK_REPEATED_NODE"] == 2


def test_a_node_without_a_temperature_is_reported(tmp_path: Path) -> None:
    tm, counts = _read(
        tmp_path,
        "$NODES\nD1 = 'none', C = 5.0;\nB2 = 'none either';\nX3 = 'nor off', C = 5.0;\n"
        "D4 = 'by name', C = 5.0, T = 20.0;\nD5 = 'by position', 20.0, 5.0;\n"
        "D6 = 'of another', T = T4 + 10.0;\n",
    )
    assert counts == {"DECK_NODE_WITHOUT_TEMPERATURE": 3, "DECK_INACTIVE_NODE": 1}
    nodes = tm.tmm.nodes
    assert [nodes.get_T(number) for number in (4, 5)] == pytest.approx([293.15, 293.15])
    assert nodes.get_T(6) == pytest.approx(303.15)


def test_a_submodels_node_without_a_temperature_is_named(tmp_path: Path) -> None:
    deck = tmp_path / "refused.d"
    panel = "$MODEL {name}\n$NODES\nD1 = 'n'{given}, C = 5.0;\n$ENDMODEL {name}\n"
    submodels = panel.format(name="PA", given=", T = 1.0") + panel.format(name="PB", given="")
    deck.write_text(f"$MODEL TOP\n{submodels}$ENDMODEL TOP\n", encoding="utf-8")
    diagnostics = ESATANReader(pc.ThermalModel("refused")).parse_analysis_file(deck)
    (record,) = [d for d in diagnostics if d.code == "DECK_NODE_WITHOUT_TEMPERATURE"]
    assert record.message.startswith("node pb:1: has no temperature")


def test_a_conductor_to_an_undefined_node_is_dropped(tmp_path: Path) -> None:
    tm, counts = _read(
        tmp_path,
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nD2 = 'b', T = 20.0, C = 1.0;\n"
        "$CONDUCTORS\nGL(1, 2) = 0.5;\nGL(1, 7) = 0.5;\n",
    )
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(0.5)
    assert counts == {"DECK_CONDUCTOR_UNKNOWN_NODE": 1}


def test_the_documented_block_by_block_example_reads_its_conductor() -> None:
    tm = pc.ThermalModel("example")
    reader = ESATANReader(tm)
    reader.parse_constants("$CONSTANTS\n$REAL\n  k = 0.5;\n")
    reader.parse_nodes("D1 = 'a', T = 20.0; D2 = 'b', T = 30.0;")
    reader.parse_conductors("GL(1,2) = k * 2;", conductor_type="GL")
    reader._apply_pending_formulas()
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(1.0)
    assert not reader.diagnostics.codes()


@pytest.mark.parametrize(
    "written",
    ["K2 = 2.0", "K2 2.0;", "5K = 2.0;", "A-B = 9.0;", "$INCLUDE more.d", "K2 2.0; K3 3.0;"],
)
@pytest.mark.parametrize("block", ["$CONSTANTS", "$LOCALS"])
def test_text_that_is_no_definition_is_reported(tmp_path: Path, block: str, written: str) -> None:
    tm, counts = _read(tmp_path, f"{block}\n$REAL\nK1 = 1.0;\n{written}\n$REAL\nK9 = 9.0;\n")
    code = {"$CONSTANTS": "DECK_CONSTANT_NOT_READ", "$LOCALS": "DECK_LOCAL_NOT_READ"}[block]
    assert counts == {code: written.count("; K") + 1}
    if block == "$CONSTANTS":
        names = {name for name in tm.tmm.parameters.data if len(name) < 3}
        assert names == {"K1", "K9"}


def test_the_name_lost_with_the_text_before_it_is_said(tmp_path: Path) -> None:
    text = "A long remark that was meant to be a comment and has no dollar before it"
    deck = tmp_path / "lost.d"
    deck.write_text(f"$MODEL LOST\n$CONSTANTS\n$REAL\n{text}\nK3 = 3.0;\n$ENDMODEL LOST\n", "utf-8")
    notes = [note.message for note in ESATANReader(pc.ThermalModel("m")).parse_analysis_file(deck)]
    assert [note for note in notes if note.endswith("K3 is not defined by it")]


@pytest.mark.parametrize("block", ["$CONSTANTS", "$LOCALS"])
def test_type_headers_in_lower_case_are_headers(tmp_path: Path, block: str) -> None:
    text = f"{block.lower()}\n$real\nK1 = 1.0;\n$integer\nK2 = 2;\n"
    tm, counts = _read(tmp_path, text)
    assert not counts
    if block == "$CONSTANTS":
        assert tm.tmm.parameters.get_parameter("K1") == 1.0
        assert tm.tmm.parameters.get_parameter("K2") == 2


def test_a_definition_after_text_that_is_none_is_read(tmp_path: Path) -> None:
    tm, counts = _read(tmp_path, "$CONSTANTS\n$REAL\nK2 2.0;\nK3 = 3.0;\n")
    assert counts == {"DECK_CONSTANT_NOT_READ": 1}
    assert tm.tmm.parameters.get_parameter("K3") == 3.0


@pytest.mark.parametrize("name", ["Q", "TIME"])
def test_a_constant_the_model_cannot_tell_from_another_is_an_error(
    tmp_path: Path, name: str
) -> None:
    # Names of constants are case-sensitive in a deck, and TIME is free; the model's are not.
    tm, counts = _read(
        tmp_path,
        f"$CONSTANTS\n$REAL\nq = 1.0;\n{name} = 20.0;\n$NODES\nD1 = 'a', T = 20.0, C = 1.0;\n",
    )
    assert tm.parameters.get_parameter("q") == 1.0
    assert counts == {"DECK_CONSTANT_NAME_IN_USE": 1}


def test_names_of_a_submodel_that_differ_only_in_case_are_told_apart(tmp_path: Path) -> None:
    # Constants are refused as in the main model; of the arrays, each keeps its values.
    tm, counts = _read(
        tmp_path,
        """$MODEL S
$NODES
D1 = 'a', T = 20.0, C = 1.0, QI = ab(1) + AB(1);
$CONSTANTS
$REAL
q = 1.0;
Q = 20.0;
$ARRAYS
$REAL
ab(2) = 1.0, 2.0;
AB(2) = 10.0, 20.0;
$ENDMODEL S
$NODES
D5 = 'm', T = 1.0, C = 1.0;
""",
    )
    submodel = tm.tmm.submodel_id("s")
    assert submodel is not None
    assert tm.tmm.nodes.get_qi(1, submodel=submodel) == 11.0
    assert tm.parameters.get_parameter("S__q") == 1.0
    assert counts["DECK_CONSTANT_NAME_IN_USE"] == 1
    assert "DECK_REPEATED_CONSTANT" not in counts


def test_a_constant_defined_twice_keeps_the_first(tmp_path: Path) -> None:
    tm, counts = _read(
        tmp_path,
        "$CONSTANTS\n$REAL\nK = 1.0;\n$CONSTANTS\n$REAL\nK = 2.0;\n"
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\n",
    )
    assert tm.parameters.get_parameter("K") == pytest.approx(1.0)
    assert counts == {"DECK_REPEATED_CONSTANT": 1}
