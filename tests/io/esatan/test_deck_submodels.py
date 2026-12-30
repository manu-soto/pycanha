"""Submodels of a ``.d`` file: several ``$MODEL``, supernodes, conductors between submodels.

The reader joins the submodels into one model (:mod:`pycanha.io.esatan.submodels`);
a file with submodels must read as the same network as the one-model file a
person would write for it by hand.
"""

from __future__ import annotations

import importlib
import re
from typing import TYPE_CHECKING, Any

import pytest

import pycanha as pc
from pycanha.io.diagnostics import Severity
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pycanha.io.esatan.submodels import Flattened

# Two submodels with the same node numbers and the same constant, local and
# array names; a supernode of the main model joins a node of each.
_TWO_PANELS = """\
$MODEL RACK
  $MODEL PANEL
    $LOCALS
      $REAL
        GP = 0.5;
    $NODES
      D1 = 'PANEL_A', T = 20.0, C = 150.0, QI = QP;
      D2 = 'PANEL_B', T = 15.0, C = 120.0;
      D3 = 'PANEL_EDGE', T = 10.0, C = 80.0, QI = 4.0;
    $ALIAS
      edge = D3;
      tip = D2;
    $CONDUCTORS
      GL(1, 2) = GP;
      GL(2, edge) = KP(2);
      GR(1, 2) = 0.05;
    $CONSTANTS
      $REAL
        QP = 6.0;
        GJ = 0.45;
    $ARRAYS
      $REAL
        KP(2) = 0.3, 0.8;
  $ENDMODEL PANEL
  $MODEL BOX
    $LOCALS
      $REAL
        GP = 1.5;
    $NODES
      D1 = 'BOX_WALL', T = 5.0, C = 300.0, QI = QP;
      D2 = 'BOX_LID', T = 0.0, C = 200.0;
      D4 = 'BOX_FOOT', T = -5.0, C = 90.0, QI = 1.0;
    $CONDUCTORS
      GL(1, 2) = GP;
      GL(2, 4) = 0.6;
    $CONSTANTS
      $REAL
        QP = 2.5;
  $ENDMODEL BOX
  $NODES
    D1 = 'JOINT' = PANEL:3 + BOX:4, T = 0.0, C = 50.0, QI = 0.5;
    D2 = 'BRACKET', T = 0.0, C = 40.0;
    B99 = 'SPACE', T = -270.0;
  $CONDUCTORS
    GL(PANEL:1, BOX:2) = 0.25;
    GL(2, PANEL:tip) = PANEL:GJ;
    GL(2, 1) = 0.7;
    GR(PANEL:1, 99) = 0.3;
    GR(BOX:1, 99) = 0.2;
    GR(2, 99) = 0.05;
  $CONSTANTS
    $CONTROL
      STEFAN = 5.670374419E-8;
$ENDMODEL RACK
"""

# What the same model is as one model, written by hand: PANEL's nodes 101-102,
# BOX's 201-202, the constituents PANEL:3 and BOX:4 in supernode 1.
_TWO_PANELS_BY_HAND = """\
$MODEL RACK
  $NODES
    D1 = 'JOINT', T = 0.0, C = 50.0, QI = 0.5;
    D2 = 'BRACKET', T = 0.0, C = 40.0;
    B99 = 'SPACE', T = -270.0;
    D101 = 'PANEL_A', T = 20.0, C = 150.0, QI = 6.0;
    D102 = 'PANEL_B', T = 15.0, C = 120.0;
    D201 = 'BOX_WALL', T = 5.0, C = 300.0, QI = 2.5;
    D202 = 'BOX_LID', T = 0.0, C = 200.0;
  $CONDUCTORS
    GL(101, 102) = 0.5;
    GL(102, 1) = 0.8;
    GR(101, 102) = 0.05;
    GL(201, 202) = 1.5;
    GL(202, 1) = 0.6;
    GL(101, 202) = 0.25;
    GL(2, 102) = 0.45;
    GL(2, 1) = 0.7;
    GR(101, 99) = 0.3;
    GR(201, 99) = 0.2;
    GR(2, 99) = 0.05;
  $CONSTANTS
    $CONTROL
      STEFAN = 5.670374419E-8;
$ENDMODEL RACK
"""

# Three levels with node numbers unique in the whole model: a supernode of the
# middle level is a constituent of a supernode of the main model.
_THREE_LEVELS = """\
$MODEL STACK
  $MODEL MID
    $MODEL LEAF
      $NODES
        D11 = 'LEAF_A', T = 40.0, C = 60.0, QI = QX;
        D12 = 'LEAF_B', T = 30.0, C = 70.0;
        D13 = 'LEAF_PAD', T = 25.0, C = 30.0, QI = 9.0;
      $CONDUCTORS
        GL(11, 12) = 0.9;
        GL(12, 13) = 0.5;
      $CONSTANTS
        $REAL
          QX = 3.0;
          GLF = 0.35;
    $ENDMODEL LEAF
    $MODEL BASE
      $NODES
        D21 = 'BASE_A', T = 10.0, C = 400.0;
        D22 = 'BASE_PAD', T = 12.0, C = 20.0, QI = 2.0;
      $CONDUCTORS
        GL(21, 22) = 1.1;
    $ENDMODEL BASE
    $NODES
      D30 = 'MID_PAD' = LEAF:13 + BASE:22, T = 20.0, C = 45.0;
      D31 = 'MID_FRAME', T = 15.0, C = 250.0, QI = 1.5;
    $CONDUCTORS
      GL(30, 31) = 0.8;
      GL(LEAF:11, 31) = LEAF:GLF;
      GR(BASE:21, LEAF:12) = 0.02;
  $ENDMODEL MID
  $MODEL ARM
    $NODES
      D41 = 'ARM_ROOT', T = 5.0, C = 80.0;
      D42 = 'ARM_TIP', T = 0.0, C = 35.0, QI = 0.8;
    $CONDUCTORS
      GL(41, 42) = 0.25;
  $ENDMODEL ARM
  $NODES
    D50 = 'MOUNT' = MID:30 + ARM:41, T = 10.0, C = 120.0;
    D51 = 'STRUT', T = 0.0, C = 2.0 * C:MID:LEAF:12, QI = 0.5 * MID:LEAF:QX;
    B90 = 'SINK', T = -20.0;
  $CONDUCTORS
    GL(50, 51) = 0.6;
    GL(MID:31, 51) = 0.3;
    GL(LEAF:12, 51) = 0.12;
    GR(ARM:42, 90) = 0.15;
    GR(MID:LEAF:11, 90) = 0.04;
$ENDMODEL STACK
"""


def _model(body: str, *, submodels: str = "", name: str = "TOP") -> str:
    return f"$MODEL {name}\n{submodels}{body}$ENDMODEL {name}\n"


_SUB = (
    "$MODEL SUB\n$NODES\nD1 = 'a', T = 1.0, C = 1.0;\nD2 = 'b', T = 2.0, C = 1.0;\n$ENDMODEL SUB\n"
)
_MAIN_NODES = "$NODES\nD1 = 'm', T = 3.0, C = 1.0;\n"


def _codes(flat: Flattened, severity: str) -> set[str]:
    return {message.code for message in flat.messages if message.severity == severity}


def _definitions(flat: Flattened) -> set[str]:
    """Every definition of the joined file, its blanks, comments and keyword lines taken out."""
    text = "\n".join(
        line.split("#", 1)[0] for line in flat.text.splitlines() if not line.strip().startswith("$")
    )
    return {"".join(part.split()) for part in text.split(";")}


@pytest.fixture
def flatten() -> Callable[..., Flattened]:
    """The join, imported here: the file collects on a reader without it."""
    flatten_text: Callable[..., Flattened] = importlib.import_module(
        "pycanha.io.esatan.submodels"
    ).flatten
    return flatten_text


# ---------------------------------------------------------------- the join


def test_clashing_numbers_are_moved_up_per_submodel(flatten: Callable[..., Flattened]) -> None:
    flat = flatten(_TWO_PANELS)
    assert flat.submodels == ("PANEL", "BOX")
    assert flat.offsets == {"PANEL": 100, "BOX": 200}
    assert flat.node_numbers == {
        "PANEL:1": 101,
        "PANEL:2": 102,
        "PANEL:3": 1,
        "BOX:1": 201,
        "BOX:2": 202,
        "BOX:4": 1,
    }
    assert flat.supernodes == {1: ("PANEL:3", "BOX:4")}
    definitions = _definitions(flat)
    for written in (
        "D101='PANEL_A',T=20.0,C=150.0,QI=PANEL__QP",
        "D201='BOX_WALL',T=5.0,C=300.0,QI=BOX__QP",
        "D1='JOINT',T=0.0,C=50.0,QI=0.5",
        "GL(102,1)=PANEL__KP(2)",
        "GL(202,1)=0.6",
        "GL(101,202)=0.25",
        "GL(2,102)=PANEL__GJ",
        "GL(201,202)=BOX__GP",
        "PANEL__GP=0.5",
    ):
        assert written in definitions, written
    assert not any(d.startswith(("D103", "D204", "D3=", "D4=")) for d in definitions)
    assert flat.names["PANEL:QP"] == "PANEL__QP"
    assert flat.names["PANEL:edge"] == "PANEL__edge"
    # Where the nodes go in pycanha-core's submodels, with their numbers as written.
    assert flat.core_names == {"PANEL": "panel", "BOX": "box"}
    assert set(flat.placements) == {
        ("PANEL", 1, 101),
        ("PANEL", 2, 102),
        ("BOX", 1, 201),
        ("BOX", 2, 202),
    }
    assert flat.flat_labels == {101: "panel:1", 102: "panel:2", 201: "box:1", 202: "box:2"}
    assert flat.core_labels["PANEL:3"] == "1"
    assert flat.core_labels["BOX:2"] == "box:2"
    assert _codes(flat, "info") == {"DECK_SUBMODELS_JOINED"}
    assert not _codes(flat, "warning") | _codes(flat, "error")


def test_unique_numbers_are_kept_and_supernodes_nest(flatten: Callable[..., Flattened]) -> None:
    flat = flatten(_THREE_LEVELS)
    assert set(flat.offsets.values()) == {0}
    assert flat.node_numbers["MID:LEAF:13"] == 50
    assert flat.node_numbers["MID:30"] == 50
    assert flat.supernodes == {50: ("MID:30", "MID:LEAF:13", "MID:BASE:22", "ARM:41")}
    definitions = _definitions(flat)
    for written in (
        "D51='STRUT',T=0.0,C=2.0*C12,QI=0.5*MID__LEAF__QX",
        "GL(12,51)=0.12",
        "GL(11,31)=MID__LEAF__GLF",
        "GL(12,50)=0.5",
        "GL(21,50)=1.1",
        "GL(50,42)=0.25",
        "GL(50,31)=0.8",
    ):
        assert written in definitions, written
    assert not _codes(flat, "error")


@pytest.mark.parametrize(
    ("numbering", "expected"),
    [
        ("auto", {"SUB:1": 11, "SUB:2": 12}),
        ("offset", {"SUB:1": 11, "SUB:2": 12}),
        ({"sub": 500}, {"SUB:1": 501, "SUB:2": 502}),
    ],
)
def test_how_the_numbers_are_chosen(
    flatten: Callable[..., Flattened], numbering: Any, expected: dict[str, int]
) -> None:
    flat = flatten(_model(_MAIN_NODES, submodels=_SUB), numbering=numbering)
    assert flat.node_numbers == expected


def test_keep_refuses_two_nodes_with_one_number(flatten: Callable[..., Flattened]) -> None:
    with pytest.raises(EsatanParseError, match=r"1 in TOP, SUB"):
        flatten(_model(_MAIN_NODES, submodels=_SUB), numbering="keep")
    with pytest.raises(EsatanParseError, match="share a number"):
        flatten(_model(_MAIN_NODES, submodels=_SUB), numbering={"SUB": 0})
    with pytest.raises(ValueError, match="names no submodel"):
        flatten(_model(_MAIN_NODES, submodels=_SUB), numbering={"OTHER": 10})


def test_repeat_copies_a_submodel_under_its_own_name(flatten: Callable[..., Flattened]) -> None:
    text = _model(
        _MAIN_NODES + "$CONDUCTORS\nGL(SUB:2, 1) = 0.3;\nGL(COPY:2, 1) = 0.35;\n",
        submodels=_SUB.replace("C = 1.0;\nD2", "C = 1.0, QI = Q;\nD2")
        + "$MODEL COPY\n  $REPEAT SUB\n$ENDMODEL COPY\n",
    ).replace("$ENDMODEL SUB\n", "$CONSTANTS\n$REAL\nQ = 2.0;\n$ENDMODEL SUB\n")
    flat = flatten(text)
    assert flat.node_numbers == {"SUB:1": 11, "SUB:2": 12, "COPY:1": 21, "COPY:2": 22}
    definitions = _definitions(flat)
    for written in ("D21='a',T=1.0,C=1.0,QI=COPY__Q", "GL(22,1)=0.35", "COPY__Q=2.0"):
        assert any(written in d for d in definitions), written


@pytest.mark.parametrize(
    ("text", "match"),
    [
        (_model(_MAIN_NODES + _SUB), "after the blocks of TOP"),
        (_model(_MAIN_NODES, submodels="$MODEL SUB\n$ELEMENT PID\n$ENDMODEL SUB\n"), "ELEMENT"),
        (_model(_MAIN_NODES, submodels="$MODEL SUB\n$NODES\n"), "has no \\$ENDMODEL"),
        (_model(_MAIN_NODES, submodels=_SUB + _SUB), "two submodels named SUB"),
        (_model(_MAIN_NODES, submodels="$MODEL C2\n$REPEAT NONE\n$ENDMODEL C2\n"), "REPEAT NONE"),
    ],
)
def test_a_tree_esatan_cannot_read_stops_the_read(
    flatten: Callable[..., Flattened], text: str, match: str
) -> None:
    with pytest.raises(EsatanParseError, match=match):
        flatten(text)


def test_what_esatan_refuses_is_an_error(flatten: Callable[..., Flattened]) -> None:
    two = _SUB + _SUB.replace("SUB", "OTHER")
    flat = flatten(_model(_MAIN_NODES + "$CONDUCTORS\nGV(SUB:1, OTHER:2) = 0.3;\n", submodels=two))
    assert _codes(flat, "error") == {"DECK_SUBMODEL_GV"}
    assert not any(d.startswith("GV") for d in _definitions(flat))

    hidden = "$MODEL MID\n" + _SUB + "$NODES\nD5 = 'p' = SUB:2, T = 8.0, C = 6.0;\n$ENDMODEL MID\n"
    flat = flatten(_model(_MAIN_NODES + "$CONDUCTORS\nGL(MID:SUB:2, 1) = 0.1;\n", submodels=hidden))
    assert _codes(flat, "error") == {"DECK_SUPERNODE_CONSTITUENT"}

    foreign = _SUB.replace("C = 1.0;\nD2", "C = 1.0, QI = QMAIN;\nD2")
    flat = flatten(_model(_MAIN_NODES + "$CONSTANTS\n$REAL\nQMAIN = 4.0;\n", submodels=foreign))
    assert _codes(flat, "error") == {"DECK_SUBMODEL_NAME"}
    assert "D11='a',T=1.0,C=1.0,QI=SUB__QMAIN" in _definitions(flat)

    flat = flatten(_model(_MAIN_NODES + "$CONDUCTORS\nGL(NONE:1, 1) = 0.1;\n", submodels=_SUB))
    assert _codes(flat, "error") == {"DECK_SUBMODEL_UNKNOWN"}
    flat = flatten(_model(_MAIN_NODES + "$CONDUCTORS\nGL(SUB:7, 1) = 0.1;\n", submodels=_SUB))
    assert _codes(flat, "error") == {"DECK_SUBMODEL_NODE"}


def test_the_main_model_names_its_own_nodes(flatten: Callable[..., Flattened]) -> None:
    """A number that only a submodel's node has is no node of the main model."""
    sub = _SUB.replace("D1 =", "D11 =").replace("D2 =", "D12 =")
    assert not _codes(flatten(_model(_MAIN_NODES, submodels=sub)), "error")
    for reference in (
        "$CONDUCTORS\nGL(1, 11) = 0.1;\n",
        "$NODES\nD5 = 'n', T = 1.0, C = 1.0, QI = T12 * 2.0;\n",
        "$VARIABLES1\n      QI1 = T12\n",
        "$VARIABLES1\n      QI1 = T12 + T:SUB:11\n",
        "$VARIABLES1\n      GL(1, 11) = 3.0\n",
    ):
        flat = flatten(_model(_MAIN_NODES + reference, submodels=sub))
        assert _codes(flat, "error") == {"DECK_SUBMODEL_NODE"}, reference
        assert "SUB:1" in next(m.text for m in flat.messages if m.severity == "error")
        assert "GL(1,11)=0.1" not in _definitions(flat)


def test_what_reads_a_submodels_node_by_its_number_is_left_out(
    flatten: Callable[..., Flattened],
) -> None:
    sub = _SUB.replace("D1 =", "D11 =").replace("D2 =", "D12 =")
    body = (
        "$NODES\nD5 = 'n', T = 1.0, C = 1.0, QI = T12 * 2.0;\n"
        "$CONDUCTORS\nGL(1, 5) = 0.1 * T12;\n"
        "$VARIABLES1\n      QI1 = T12\n      QI1 = GL(1, 12)\n"
    )
    flat = flatten(_model(_MAIN_NODES + body, submodels=sub))
    assert not re.search(r"\bT12\b|GL\(1, ?12\)", flat.text)
    # Once for each way of writing it, not for each place.
    assert len([m for m in flat.messages if m.severity == "error"]) == 2


def test_a_fortran_routine_of_the_main_model_is_taken_as_it_is(
    flatten: Callable[..., Flattened],
) -> None:
    sub = _SUB.replace("D1 =", "D11 =").replace("D2 =", "D12 =")
    routine = (
        "      SUBROUTINE FOO(T11, R) LANG = FORTRAN\n      DOUBLE PRECISION T11, R\n"
        "      R = T11\n      RETURN\n      END\n"
    )
    flat = flatten(_model(_MAIN_NODES + "$SUBROUTINES\n" + routine, submodels=sub))
    assert not _codes(flat, "error")
    assert routine in flat.text
    after = "      SUBROUTINE BAR LANG = MORTRAN\n      QI1 = T11\n      END\n"
    flat = flatten(_model(_MAIN_NODES + "$SUBROUTINES\n" + routine + after, submodels=sub))
    assert _codes(flat, "error") == {"DECK_SUBMODEL_NODE"}


def test_the_edits_of_a_format_are_no_entities(flatten: Callable[..., Flattened]) -> None:
    write = "$VARIABLES1\n      WRITE(6, 900) T1\n900   FORMAT(A11, T11, 1X,\n     &  T12, F8.2)\n"
    sub = _SUB.replace("$ENDMODEL SUB", write.replace("T11", "T2") + "$ENDMODEL SUB")
    flat = flatten(_model(_MAIN_NODES + write, submodels=sub))
    assert not _codes(flat, "error")
    assert "FORMAT(A11, T11, 1X," in flat.text
    assert "FORMAT(A11, T2, 1X," in flat.text


def test_a_conductor_inside_a_supernode_is_dropped(flatten: Callable[..., Flattened]) -> None:
    body = "$NODES\nD5 = 'p' = SUB:1 + SUB:2, T = 1.0;\n$CONDUCTORS\nGL(SUB:1, SUB:2) = 9.0;\n"
    flat = flatten(_model(body, submodels=_SUB))
    assert _codes(flat, "info") == {"DECK_SUBMODELS_JOINED", "DECK_SUPERNODE_INTERNAL"}
    assert not any(d.startswith("GL") for d in _definitions(flat))


def test_operations_of_the_submodels_come_first(flatten: Callable[..., Flattened]) -> None:
    sub = _SUB.replace(
        "$ENDMODEL SUB",
        "$VARIABLES1\n      QI1 = T2\n$EXECUTION\n      CALL SOLVFM\n$ENDMODEL SUB",
    )
    body = _MAIN_NODES + "$VARIABLES1\n      QI1 = 2.0\n$EXECUTION\n      CALL SOLVIT\n"
    flat = flatten(_model(body, submodels=sub))
    variables1 = flat.text.split("$VARIABLES1", 1)[1].split("$EXECUTION", 1)[0]
    assert variables1.index("QI11 = T12") < variables1.index("QI1 = 2.0")
    assert "SOLVFM" not in flat.text
    assert "DECK_SUBMODEL_BLOCK_IGNORED" in _codes(flat, "info")


def test_a_submodel_in_another_temperature_unit(flatten: Callable[..., Flattened]) -> None:
    sub = _SUB.replace("$MODEL SUB", "$MODEL SUB, TEMP = K").replace("T = 2.0", "T = 280.0")
    flat = flatten(_model(_MAIN_NODES, submodels=sub))
    assert "D12='b',T=280.0[K],C=1.0" in _definitions(flat)
    # A submodel without TEMP is in Celsius whatever the main model's unit.
    flat = flatten(
        _model(_MAIN_NODES, submodels=_SUB).replace("$MODEL TOP", "$MODEL TOP, TEMP = K")
    )
    assert "D12='b',T=2.0[C],C=1.0" in _definitions(flat)
    assert "D1='m',T=3.0,C=1.0" in _definitions(flat)


def test_aliases_keep_their_case(flatten: Callable[..., Flattened]) -> None:
    sub = _SUB.replace("$ENDMODEL SUB", "$ALIAS\nprobe = D2;\n$ENDMODEL SUB")
    flat = flatten(_model(_MAIN_NODES + "$CONDUCTORS\nGL(SUB:probe, 1) = 0.2;\n", submodels=sub))
    assert "GL(12,1)=0.2" in _definitions(flat)
    flat = flatten(_model(_MAIN_NODES + "$CONDUCTORS\nGL(SUB:Probe, 1) = 0.2;\n", submodels=sub))
    assert _codes(flat, "error") == {"DECK_SUBMODEL_NODE"}


# ----------------------------------------------------------- the reader


def _read(
    tmp_path: Path, text: str, name: str, **kwargs: Any
) -> tuple[pc.ThermalModel, ESATANReader]:
    deck = tmp_path / f"{name}.d"
    deck.write_text(text, encoding="utf-8")
    tm = pc.ThermalModel(name)
    reader = ESATANReader(tm, **kwargs)
    reader.parse_analysis_file(deck)
    return tm, reader


def _network(tm: pc.ThermalModel) -> dict[str, Any]:
    """Every node with its type, T, C and QI; every GL and GR by its node pair."""
    nodes = tm.tmm.nodes

    def number(idx: int) -> int:
        found = nodes.get_node_num_from_idx(idx)
        assert found is not None
        return found

    out: dict[str, Any] = {
        "nodes": {
            n: (str(nodes.get_type(n)), nodes.get_T(n), nodes.get_C(n), nodes.get_qi(n))
            for n in map(number, range(nodes.num_nodes))
        }
    }
    for kind, matrices in (
        ("GL", tm.tmm.conductive_couplings.matrices()),
        ("GR", tm.tmm.radiative_couplings.matrices()),
    ):
        pairs: dict[tuple[int, int], float] = {}
        for k in range(matrices.num_total_couplings):
            idx1, idx2, value = matrices.get_idxs_and_coupling_value_from_coupling_idx(k)
            first, second = sorted((number(idx1), number(idx2)))
            pairs[first, second] = value
        out[kind] = pairs
    return out


def test_operations_text_in_the_core_syntax() -> None:
    core_syntax = importlib.import_module("pycanha.io.esatan.submodels").core_syntax
    labels = {101: "panel:1", 102: "panel:2"}
    text = (
        "      QI101 = 0.5 * T102 + T7\n"
        "C     T101 in a comment line\n"
        "      GL(101, 7) = GL(7, 102) * 2.0  # T101\n"
        "      CALL PRINT('T101')"
    )
    assert core_syntax(text, labels) == (
        "      QI:panel:1 = 0.5 * T:panel:2 + T7\n"
        "C     T101 in a comment line\n"
        "      GL(panel:1, 7) = GL(7, panel:2) * 2.0  # T101\n"
        "      CALL PRINT('T101')"
    )


def test_a_model_of_submodels_reads_as_its_one_model_equivalent(tmp_path: Path) -> None:
    joined, reader = _read(tmp_path, _TWO_PANELS, "joined")
    by_hand, _ = _read(tmp_path, _TWO_PANELS_BY_HAND, "by_hand")
    tmm = joined.tmm
    panel, box = tmm.submodel_id("panel"), tmm.submodel_id("box")
    assert panel is not None
    assert box is not None
    nodes = tmm.nodes
    # Each submodel's nodes in its own submodel, numbered as in the file.
    assert nodes.get_T(1, submodel=panel) == pytest.approx(293.15)
    assert nodes.get_T(1, submodel=box) == pytest.approx(278.15)
    assert nodes.get_qi(1, submodel=panel) == pytest.approx(6.0)
    assert not nodes.is_node(3, submodel=panel)  # a constituent of supernode 1
    assert nodes.is_node(1)
    conductive = tmm.conductive_couplings
    assert conductive.get_coupling_value(2, 1, submodel_1=panel, submodel_2=0) == pytest.approx(0.8)
    assert conductive.get_coupling_value(1, 2, submodel_1=panel, submodel_2=box) == pytest.approx(
        0.25
    )
    # Flattened as the model written by hand numbers them, the same network.
    tmm.flatten([panel, box], [100, 200])
    expected = _network(by_hand)
    got = _network(joined)
    assert got["nodes"].keys() == expected["nodes"].keys()
    for number, values in expected["nodes"].items():
        assert got["nodes"][number] == pytest.approx(values), number
    for kind in ("GL", "GR"):
        assert got[kind].keys() == expected[kind].keys(), kind
        for pair, value in expected[kind].items():
            assert got[kind][pair] == pytest.approx(value), (kind, pair)
    assert reader.submodels == ("PANEL", "BOX")
    assert reader.submodel_nodes["PANEL:2"] == "panel:2"
    assert reader.submodel_nodes["BOX:4"] == "1"
    assert reader.supernodes == {"1": ("PANEL:3", "BOX:4")}
    assert reader.submodel_names["BOX:QP"] == "BOX__QP"
    assert reader.node_labels["panel:1"] == "PANEL_A"
    assert "DECK_SUBMODEL_NODES_PLACED" in reader.diagnostics.codes()
    assert not [d.code for d in reader.diagnostics if d.severity != Severity.INFO]


def test_entities_and_constants_of_submodels_in_expressions(tmp_path: Path) -> None:
    tm, reader = _read(tmp_path, _THREE_LEVELS, "stack")
    tmm = tm.tmm
    leaf, mid = tmm.submodel_id("mid__leaf"), tmm.submodel_id("mid")
    assert leaf is not None
    assert mid is not None
    nodes = tmm.nodes
    assert nodes.get_C(51) == pytest.approx(140.0)
    assert nodes.get_qi(51) == pytest.approx(1.5)
    assert nodes.get_qi(11, submodel=leaf) == pytest.approx(3.0)
    assert nodes.get_C(50) == pytest.approx(120.0)
    assert nodes.get_qi(50) == pytest.approx(0.0)
    assert not nodes.is_node(13, submodel=leaf)
    assert not nodes.is_node(30, submodel=mid)
    conductive = tmm.conductive_couplings
    assert conductive.get_coupling_value(11, 31, submodel_1=leaf, submodel_2=mid) == pytest.approx(
        0.35
    )
    assert conductive.get_coupling_value(12, 50, submodel_1=leaf, submodel_2=0) == pytest.approx(
        0.5
    )
    assert reader.submodel_nodes["MID:BASE:22"] == "50"
    assert reader.submodel_nodes["MID:LEAF:12"] == "mid__leaf:12"


@pytest.mark.parametrize(
    ("unit", "on_the_copy", "kelvin", "warned"),
    [
        (", TEMP = K", "", 300.0, False),
        (", TEMP = K", ", TEMP = C", 300.0, True),
        ("", ", TEMP = K", 573.15, True),
        ("", ", TEMP = C", 573.15, False),
    ],
)
def test_a_repeated_submodel_keeps_the_unit_of_its_temperatures(
    tmp_path: Path, unit: str, on_the_copy: str, kelvin: float, warned: bool
) -> None:
    subs = (
        f"$MODEL SUB{unit}\n$NODES\nD1 = 'a', T = 300.0, C = 1.0;\n$ENDMODEL SUB\n"
        f"$MODEL COPY{on_the_copy}\n$REPEAT SUB\n$ENDMODEL COPY\n"
    )
    tm, reader = _read(tmp_path, _model(_MAIN_NODES, submodels=subs), "copies")
    for name in ("sub", "copy"):
        submodel = tm.tmm.submodel_id(name)
        assert submodel is not None
        assert tm.tmm.nodes.get_T(1, submodel=submodel) == pytest.approx(kelvin)
    assert ("DECK_MODEL_OPTION" in {d.code for d in reader.diagnostics}) == warned


def test_the_options_of_a_repeated_submodel_are_reported_with_its_own_name(
    tmp_path: Path,
) -> None:
    subs = (
        "$MODEL SUB, GLOBALFILE = a.dat\n$NODES\nD1 = 'a', T = 300.0, C = 1.0;\n$ENDMODEL SUB\n"
        "$MODEL COPY, REALLOC = b\n$REPEAT SUB\n$ENDMODEL COPY\n"
    )
    _, reader = _read(tmp_path, _model(_MAIN_NODES, submodels=subs), "options")
    messages = [d.message for d in reader.diagnostics if d.code == "DECK_MODEL_OPTION"]
    assert len(messages) == 2
    assert "$MODEL SUB: options 'GLOBALFILE = a.dat'" in messages[0]
    assert "$MODEL COPY: options 'REALLOC = b'" in messages[1]


def test_operations_name_the_placed_nodes(tmp_path: Path) -> None:
    sub = _SUB.replace(
        "$ENDMODEL SUB",
        "$VARIABLES1\n      QI1 = 0.5 * T2\n      GL(1, 2) = 0.3\n$ENDMODEL SUB",
    )
    text = _model(_MAIN_NODES + "$CONDUCTORS\nGL(SUB:1, 1) = 0.2;\n", submodels=sub)
    tm, reader = _read(tmp_path, text, "ops")
    variables1 = reader.block_texts["$VARIABLES1"]
    assert "QI:sub:1 = 0.5 * T:sub:2" in variables1
    assert "GL(sub:1, sub:2) = 0.3" in variables1
    assert tm.tmm.submodel_id("sub") is not None


def test_strict_stops_at_what_esatan_refuses(tmp_path: Path) -> None:
    text = _model(
        _MAIN_NODES + "$CONDUCTORS\nGV(SUB:1, OTHER:2) = 0.3;\n",
        submodels=_SUB + _SUB.replace("SUB", "OTHER"),
    )
    with pytest.raises(EsatanParseError, match="GV"):
        _read(tmp_path, text, "strict", strict=True)
    _, reader = _read(tmp_path, text, "lenient")
    assert "DECK_SUBMODEL_GV" in reader.diagnostics.codes()
