"""``run`` on decks whose submodels have operations blocks of their own.

ESATAN-TMS makes a subroutine of each block of each submodel, so labels, local
variables, ``RETURN`` and routines are the submodel's.  The temperatures are the
heat over the conductances to the sink at 0 deg C.
"""

from __future__ import annotations

import csv
from typing import TYPE_CHECKING

import pytest

from pycanha.io.esatan import DeckNotSupportedError, DeckRun, run
from pycanha.io.esatan.ops import OpsUnsupportedError
from pycanha.io.esatan.submodels import calling_order, split_operations
from pycanha.tmm import keys

from .ops.blocks import fixed_form

if TYPE_CHECKING:
    from pathlib import Path

#: Two nodes in line to the sink, 2 W into the first: 12 and 8 deg C; BOX with 3 W: 6 deg C.
PANEL = """\
$NODES
D1 = 'SKIN', T = 20.0, C = 10.0, QI = 2.0;
D2 = 'RIB', T = 20.0, C = 10.0;
$CONDUCTORS
GL(1, 2) = 0.5;"""
BOX = "$NODES\nD1 = 'WALL', T = 20.0, C = 10.0, QI = 3.0;"
MAIN = """\
$NODES
B1 = 'SINK', T = 0.0;
$CONDUCTORS
GL(PANEL:2, 1) = 0.25;
GL(BOX:1, 1) = 0.5;
$CONSTANTS
$CONTROL
RELXCA = 1.0D-9; NLOOP = 500;
$EXECUTION
      CALL SOLVFM"""


def _block(name: str, *lines: str) -> str:
    return f"\n${name}\n{fixed_form(*lines)}"


def _deck(folder: Path, panel: str = "", box: str = "", main: str = "", data: str = MAIN) -> Path:
    """The deck with these operations blocks added to each model."""
    models = [
        "$MODEL TOP",
        f"$MODEL PANEL\n{PANEL}{panel}\n$ENDMODEL PANEL",
        f"$MODEL BOX\n{BOX}{box}\n$ENDMODEL BOX",
        f"{data}{main}",
        "$ENDMODEL TOP\n",
    ]
    path = folder / "two.d"
    path.write_text("\n".join(models), encoding="latin-1")
    return path


def _temperatures(result: DeckRun) -> list[float]:
    """Those of PANEL:1, PANEL:2 and BOX:1, in deg C."""
    with (result.directory / "two_steady_T.csv").open(encoding="utf-8", newline="") as file:
        names, *_, last = csv.reader(file)
    found = dict(zip(names, last, strict=True))
    return [float(found[name]) for name in ("T:panel:1", "T:panel:2", "T:box:1")]


@pytest.mark.parametrize(
    ("panel", "box", "expected"),
    [
        pytest.param(("RETURN",), ("QI1 = 7.0D0",), (12.0, 8.0, 14.0), id="return"),
        pytest.param(
            ("IF (T1 .GT. -500.0D0) GOTO 10", "QI1 = 1.0D0", "10| CONTINUE"),
            ("QI1 = 7.0D0", "IF (T1 .GT. -500.0D0) GOTO 10", "QI1 = 1.0D0", "10| CONTINUE"),
            (12.0, 8.0, 14.0),
            id="labels",
        ),
        pytest.param(
            ("DOUBLE PRECISION X", "X = 4.0D0", "QI1 = X"),
            ("INTEGER X", "X = 5.5D0", "QI1 = X"),
            (24.0, 16.0, 10.0),
            id="local names",
        ),
    ],
)
def test_each_submodels_block_is_a_subroutine(
    tmp_path: Path, panel: tuple[str, ...], box: tuple[str, ...], expected: tuple[float, ...]
) -> None:
    deck = _deck(tmp_path, _block("VARIABLES1", *panel), _block("VARIABLES1", *box))
    assert _temperatures(run(deck)) == pytest.approx(expected)


def test_a_local_of_one_submodel_has_no_value_in_another(tmp_path: Path) -> None:
    deck = _deck(tmp_path, _block("VARIABLES1", "P = 4.0"), _block("VARIABLES1", "QI1 = P"))
    with pytest.raises(DeckNotSupportedError, match=r"P has no value.*that the submodel sees"):
        run(deck)


HEAT = _block("SUBROUTINES", "SUBROUTINE HEAT", "QI1 = {}", "END")


def test_each_submodel_has_its_own_routines(tmp_path: Path) -> None:
    call = _block("VARIABLES1", "CALL HEAT")
    deck = _deck(tmp_path, HEAT.format("4.0D0") + call, HEAT.format("5.0D0") + call)
    assert _temperatures(run(deck)) == pytest.approx((24.0, 16.0, 10.0))


def test_the_main_model_calls_a_routine_of_a_submodel_by_its_path(tmp_path: Path) -> None:
    panel, call = HEAT.format("4.0D0"), "\n$VARIABLES1\n" + fixed_form("CALL {}")
    deck = _deck(tmp_path, panel, HEAT.format("5.0D0"), call.format("PANEL:HEAT"))
    assert _temperatures(run(deck)) == pytest.approx((24.0, 16.0, 6.0))
    with pytest.raises(DeckNotSupportedError, match="HEAT") as caught:
        run(_deck(tmp_path, panel, "", call.format("HEAT")))
    assert [problem.allow for problem in caught.value.problems] == [None]


def test_a_function_of_a_submodel_keeps_the_type_of_its_name(tmp_path: Path) -> None:
    """NUMB is INTEGER and HLOAD is not, whatever the submodels are called."""
    load = _block(
        "SUBROUTINES", "FUNCTION HLOAD(X)", "DOUBLE PRECISION X", "HLOAD = X + 0.5D0", "END"
    )
    numb = _block(
        "SUBROUTINES", "FUNCTION NUMB(X)", "DOUBLE PRECISION X", "NUMB = X + 0.5D0", "END"
    )
    deck = _deck(
        tmp_path,
        numb + _block("VARIABLES1", "INTEGER NUMB", "QI1 = NUMB(3.7D0)"),
        load + _block("VARIABLES1", "QI1 = HLOAD(4.5D0)"),
    )
    assert _temperatures(run(deck)) == pytest.approx((24.0, 16.0, 10.0))


@pytest.mark.parametrize(
    ("line", "construct"),
    [
        ("CALL STATST('N2', 'B')", "library routine on the nodes of a submodel"),
        (
            "CALL PRNCSV(' ', 'T', CURRENT, 'NODE', 'P.CSV')",
            "library routine on the nodes of a submodel",
        ),
        ("I = D2", "node identifier in a submodel"),
        ("QI1 = QI1(1)", "node offset in a submodel"),
        ("QI1 = GL(I, 2)", "conductor of a submodel by variables"),
    ],
)
def test_what_would_mean_other_nodes_is_refused_in_a_submodel(
    tmp_path: Path, line: str, construct: str
) -> None:
    deck = _deck(tmp_path, _block("VARIABLES1", line))
    with pytest.raises(DeckNotSupportedError) as caught:
        run(deck)
    assert {problem.allow for problem in caught.value.problems} == {construct}
    assert caught.value.problems[0].where == "$VARIABLES1 of PANEL line 1"
    result = run(deck, allow=(construct,))
    assert _temperatures(result)[2] == pytest.approx(6.0)


@pytest.mark.parametrize(
    ("designator", "construct"),
    [
        ("ONLY", "submodel designator other than CURRENT"),
        ("CURRENT:ONLY", "submodel reference"),
        ("PANEL", "submodel designator other than CURRENT"),
    ],
)
def test_a_routine_of_the_main_model_works_on_all_of_it(
    tmp_path: Path, designator: str, construct: str
) -> None:
    """CURRENT is the main model with its submodels; a part of it is refused."""
    call = "CALL SETNDR(' ', 'QI', 4.0D0, {})"
    whole = run(_deck(tmp_path, main=_block("VARIABLES1", call.format("CURRENT"))))
    assert _temperatures(whole) == pytest.approx((40.0, 32.0, 8.0))
    with pytest.raises(DeckNotSupportedError) as caught:
        run(_deck(tmp_path, main=_block("VARIABLES1", call.format(designator))))
    assert [problem.allow for problem in caught.value.problems] == [construct]


@pytest.mark.parametrize(
    "reference",
    [("GL(1,", "&| 2) = 1.0D0"), ("GL(1", "&| ,", "&| 2) = 1.0D0"), ("GL(1, 2)", "&| = 1.0D0")],
)
def test_a_conductor_that_goes_on_in_the_next_line_is_the_submodels(
    tmp_path: Path, reference: tuple[str, ...]
) -> None:
    """The main model has the pair 1, 2 too, which stays as it is."""
    data = MAIN.replace("$CONDUCTORS", "D2 = 'PLATE', T = 20.0, C = 1.0, QI = 1.0;\n$CONDUCTORS")
    data = data.replace("$CONSTANTS", "GL(2, 1) = 0.5;\n$CONSTANTS")
    block = _block("VARIABLES1", *reference).replace("    & ", "     &")
    result = run(_deck(tmp_path, panel=block, data=data))
    assert _temperatures(result) == pytest.approx((10.0, 8.0, 6.0))
    assert result.solutions["steady"].T.values[-1, 1] - 273.15 == pytest.approx(2.0)


def test_a_concatenated_name_can_go_on_in_the_next_line(tmp_path: Path) -> None:
    block = _block("VARIABLES1", "QI:BOX:", "&| 1 = 4.0D0").replace("    & ", "     &")
    assert _temperatures(run(_deck(tmp_path, main=block))) == pytest.approx((12.0, 8.0, 8.0))


@pytest.mark.parametrize(
    "lines",
    [
        ("QI1 = WAT", "&|TS + 1.0D0"),
        ("QI1 = W", "&|AT", "&|TS + 1.0D0"),
        ("Q", "&|I1 = WATTS + 1.0D0"),
        ("QI1 = WATTS + 1.0", "&|D0"),
        ("QI1 = 0.0D0 +", *["&| 0.0D0 +"] * 6, "&| WATTS + 1.0D0"),
        ("IF (T1 .GT. -500.0D0) QI1 = WA", "&|TTS + 1.0D0"),
    ],
    ids=["constant", "three-lines", "target", "number", "long", "logical-if"],
)
def test_a_name_that_goes_on_in_the_next_line_is_the_submodels(
    tmp_path: Path, lines: tuple[str, ...]
) -> None:
    """WATTS is 3 W in PANEL, and the main model has one of 7 W."""
    data = MAIN.replace("$CONTROL", "$REAL\nWATTS = 7.0;\n$CONTROL")
    block = _block("VARIABLES1", *lines).replace("    & ", "     &")
    result = run(_deck(tmp_path, panel=f"\n$CONSTANTS\n$REAL\nWATTS = 3.0;{block}", data=data))
    assert _temperatures(result) == pytest.approx((24.0, 16.0, 6.0))


@pytest.mark.parametrize(
    "panel",
    [
        _block("VARIABLES1", "X = 3.0D0", "QI1 = X"),
        # Declared in one block, and not in the other that uses it.
        _block("VARIABLES1", "DOUBLE PRECISION X", "X = 3.0D0", "QI1 = X")
        + _block("VARIABLES2", "X = 9.0D0"),
        _block("VARIABLES1", "DOUBLE PRECISION X(3)", "X(2) = 3.0D0", "QI1 = X(2)"),
        _block("VARIABLES1", "DO 10 KEEP = 1, 3", "QI1 = KEEP * 1.0D0", "10| CONTINUE"),
        _block("VARIABLES1", "DIMENSION X(3)", "X(2) = 3.0D0", "QI1 = X(2)"),
        _block("VARIABLES1", "DOUBLE PRECISION Y,", "&| X", "X = 3.0D0", "QI1 = X").replace(
            "    & ", "     &"
        ),
        _block("SUBROUTINES", "SUBROUTINE GIVE(X)", "DOUBLE PRECISION X", "QI1 = X", "END")
        + _block("VARIABLES1", "CALL GIVE(3.0D0)"),
    ],
    ids=[
        *("undeclared", "declared-once", "array", "do-variable"),
        *("dimension", "declared-in-two-lines", "dummy-argument"),
    ],
)
def test_a_local_variable_called_as_a_constant_of_another_model_is_local(
    tmp_path: Path, panel: str
) -> None:
    """The main model's X and KEEP keep their values, 7 W into BOX:1 the second time."""
    data = MAIN.replace("$CONTROL", "$REAL\nX = 7.0;\n$INTEGER\nKEEP = 7;\n$CONTROL")
    data = f"{data}\n      CALL SOLVFM"
    given = _block("VARIABLES1", "QI:BOX:1 = X * KEEP / 7")
    result = run(_deck(tmp_path, panel=panel, main=given, data=data))
    assert _temperatures(result) == pytest.approx((18.0, 12.0, 14.0))


def test_a_node_shared_by_two_groups_is_named_as_in_the_deck(tmp_path: Path) -> None:
    block = _block("VARIABLES1", "QI:BOX:1 = FLUXGL('SKIN', CURRENT, 'SKIN', CURRENT)")
    with pytest.raises(OpsUnsupportedError, match="the groups share nodes panel:1"):
        run(_deck(tmp_path, main=block))


@pytest.mark.parametrize(
    ("offset", "expected"),
    [(1, (42.0, 28.0, 6.0)), (2, (40.0, 36.0, 6.0)), (3, (12.0, 8.0, 14.0))],
)
def test_a_node_offset_of_the_main_model_goes_on_into_the_submodels(
    tmp_path: Path, offset: int, expected: tuple[float, float, float]
) -> None:
    """7 W on one of them; they count in the order of the models: the sink, PANEL's two, BOX's."""
    result = run(_deck(tmp_path, main=_block("VARIABLES1", f"QI1({offset}) = 7.0D0")))
    assert _temperatures(result) == pytest.approx(expected)


def test_reports_name_the_nodes_of_a_submodel(tmp_path: Path) -> None:
    outputs = _block(
        "OUTPUTS",
        "CALL PRNDTB(' ', 'T', CURRENT)",
        "CALL PRNCSV(' ', 'GL', CURRENT, 'ENTITY', 'P.CSV')",
    )
    result = run(_deck(tmp_path, main=outputs))
    listing = (result.directory / "two_listing.out").read_text(encoding="latin-1")
    assert "PANEL:2".lower() in listing.lower()
    heading = (result.directory / "P.CSV").read_text(encoding="latin-1").upper()
    assert "GL:(PANEL:1;PANEL:2)" in heading
    assert str(keys.key(1, 1)) not in heading + listing


def test_the_submodels_run_before_the_model_that_holds_them() -> None:
    submodels = ("MID", "MID:LEAF", "MID:LEAF:TIP", "MID:TWO", "MID2", "ARM", "ARM:END")
    assert calling_order(submodels) == [
        *("MID:LEAF:TIP", "MID:LEAF", "MID:TWO", "MID"),
        *("MID2", "ARM:END", "ARM"),
    ]
    assert calling_order(()) == []


def test_the_operations_of_each_model_are_separated() -> None:
    assert split_operations("      QI1 = 1.0D0\n") == [(0, 1, "      QI1 = 1.0D0\n")]
    text = (
        "C ---- operations of model 2 ----\n      A = 1\n\n"
        "C ---- operations of model 0 ----\n      B = 2\n"
    )
    assert split_operations(text) == [(2, 2, "      A = 1\n\n"), (0, 5, "      B = 2\n")]
