"""Reports to the listing: PRNDTB, PRTNSM, PRQNOD, and the Output they write to (own numbers)."""

from __future__ import annotations

import io
import math
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import (
    OpsRuntimeError,
    OpsUnsupportedError,
    Output,
    ThermalModelView,
    default_library,
    utilities,
)
from pycanha.io.esatan.ops.ftypes import FType
from pycanha.io.esatan.ops.output import fortran_number, number_format

from .blocks import run_block

if TYPE_CHECKING:
    from pathlib import Path

TABS = 273.15
SIGMA = 5.6686e-8
MOMENT = datetime(2026, 12, 15, 3, 33, 2)
#: number: (deck temperature, C, QI, label)
NODES = {
    30: (40.0, 50.0, 0.0, "PLATE C"),
    10: (20.0, 100.0, 1.0, "PLATE A"),
    20: (60.0, 300.0, 2.0, "PLATE B"),
}
GL = {(10, 20): 0.5, (20, 30): 0.25}
GR = {(10, 30): 0.1}


@pytest.fixture(autouse=True)
def _clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(utilities, "now", lambda: MOMENT)


@pytest.fixture
def model() -> ThermalModel:
    tm = ThermalModel("REPS")
    for number, (t, c, qi, _) in NODES.items():
        node = pcc.tmm.Node(number)
        node.T, node.C, node.qi = t + TABS, c, qi
        tm.tmm.add_node(node)
    for (a, b), g in GL.items():
        tm.tmm.add_conductive_coupling(a, b, g)
    for (a, b), g in GR.items():
        tm.tmm.add_radiative_coupling(a, b, g)
    return tm


def _view(model: ThermalModel, **options: Any) -> ThermalModelView:
    labels = {n: v[3] for n, v in NODES.items()}
    return ThermalModelView(model, temperature_offset=TABS, labels=labels, control={}, **options)


def _report(
    model: ThermalModel,
    *lines: str,
    diagnostics: DiagnosticCollector | None = None,
    **options: Any,
) -> list[list[str]]:
    """The pages the statements write, each without its title and date lines."""
    output = Output()
    collector = diagnostics if diagnostics is not None else DiagnosticCollector(strict=True)
    run_block(
        _view(model, **options),
        *lines,
        library=default_library(),
        output=output,
        diagnostics=collector,
    )
    pages: list[list[str]] = []
    for line in output.lines:
        if line == "1":
            pages.append([])
        else:
            pages[-1].append(line)
    return [page[2:] for page in pages]


HEAD = ["", "", "", "", "", "  TIMEN =      0.00", "", ""]
BANNER = "+REPS".ljust(81)


def _f(value: float) -> str:
    return f"{value:10.2f}"


def test_prndtb_tabulates_node_entities(model: ThermalModel) -> None:
    (page,) = _report(model, "CALL PRNDTB(' ', 'T, C, QI', CURRENT)")
    rows = [
        f"{n:13d}    {_f(NODES[n][0])}    {_f(NODES[n][1])}    {_f(NODES[n][2])}"
        for n in (10, 20, 30)
    ]
    header = ("          NODE" + "          T   " + "          C   " + "          QI  ").ljust(80)
    assert page == [
        *HEAD,
        " TABLE OUTPUT WITH ZENTS = 'T,C,QI'",
        " FOR NODES OF ZLABEL = ' '",
        "",
        " " + "=" * 80,
        "",
        "",
        BANNER,
        "",
        "",
        header,
        "",
        *rows,
        "",
    ]


def test_prndtb_sorts_by_an_entity_without_printing_it(model: ThermalModel) -> None:
    (page,) = _report(model, "CALL PRNDTB('#10-30', 'T-DEC, L', CURRENT)")
    body = page[page.index(BANNER) + 3 :]
    assert body[0] == ("          NODE" + "   LABEL" + " " * 20).ljust(80)
    assert body[2:5] == [f"{n:13d}    {NODES[n][3]:<24}" for n in (20, 30, 10)]


def test_prndtb_splits_wide_tables_and_prints_seven_entities(model: ThermalModel) -> None:
    diagnostics = DiagnosticCollector()
    (page,) = _report(
        model,
        "CALL PRNDTB(' ', 'L, T, C, QS, QA, QE, QI, QR, A', CURRENT)",
        diagnostics=diagnostics,
    )
    headers = [line for line in page if line.startswith("          NODE")]
    assert [h.split() for h in headers] == [
        ["NODE", "LABEL", "T", "C"],
        ["NODE", "QS", "QA", "QE", "QI"],
    ]
    assert diagnostics.codes() == {"OPS_REPORT_CUT"}


def test_prndtb_columns_of_user_entities(model: ThermalModel) -> None:
    entities = {"X": FType.DOUBLE, "NCOUNT": FType.INTEGER, "CTAG": FType.CHARACTER}
    (page,) = _report(
        model,
        "X10 = 1.5D0",
        "NCOUNT20 = 5",
        "CTAG30 = 'HOT'",
        "CALL PRNDTB(' ', 'X, NCOUNT, CTAG', CURRENT)",
        user_node_entities=entities,
    )
    body = page[page.index(BANNER) + 3 :]
    assert body[0] == (
        "          NODE" + "X".rjust(13) + " " + "NCOUNT".rjust(13) + " " + "CTAG".rjust(13) + " "
    ).ljust(80)
    assert body[2] == f"{10:13d}    {_f(1.5)}    {0:10d}    {'':<24}"
    assert body[4] == f"{30:13d}    {_f(0.0)}    {0:10d}    {'HOT':<24}"


def test_prtnsm_sums_entities_and_conductors(model: ThermalModel) -> None:
    (page,) = _report(model, "CALL PRTNSM('#10-20', 'QI, C, GL, GR', CURRENT)")
    assert page[len(HEAD) :] == [
        "     SUMS OF ENTITIES FOR NODES OF ZLABEL = '#10-20'",
        "",
        "",
        "",
        "",
        BANNER,
        "",
        "     SUM OF ENTITY QI  =  " + f"{3.0:12.2f}",
        "",
        "     SUM OF ENTITY C   =  " + f"{400.0:12.2f}",
        "",
        "     SUM OF ENTITY GL  =  " + f"{0.75:12.2f}",
        "",
        "     SUM OF ENTITY GR  =  " + f"{0.1:12.2f}",
    ]


def test_prqnod_prints_the_flow_into_each_node(model: ThermalModel) -> None:
    (page,) = _report(model, "CALL PRQNOD('#20-30', CURRENT)")

    def k(n: int) -> float:
        return NODES[n][0] + TABS

    linear = [
        ("(20,10)", 0.5 * (20.0 - 60.0)),
        ("(20,30)", 0.25 * (40.0 - 60.0)),
        ("(30,20)", 0.25 * 20.0),
    ]
    radiative = [("(30,10)", 0.1 * SIGMA * (k(10) ** 4 - k(30) ** 4))]

    def cell(label: str, value: float) -> str:
        return f"{label} : {_f(value)}"

    assert page[len(HEAD) :] == [
        "",
        " HEAT FLUX IN CONDUCTORS ATTACHED TO NODES OF ZLABEL = '#20-30'",
        "",
        "",
        "",
        "",
        BANNER,
        "",
        " LINEAR    HEAT FLUX",
        " " + "     ".join(cell(*item) for item in linear),
        "",
        " RADIATIVE HEAT FLUX",
        " " + cell(*radiative[0]),
    ]


def test_format_sets_the_numbers_of_prtnsm_and_prqnod(model: ThermalModel) -> None:
    sums, flows = _report(
        model,
        "FORMAT = '(F10.4)'",
        "CALL PRTNSM('#10', 'QI', CURRENT)",
        "CALL PRQNOD('#10', CURRENT)",
    )
    assert sums[-1] == "     SUM OF ENTITY QI  =      1.0000"
    assert flows[-4] == " (10,20) :    20.0000"


def test_the_page_header(model: ThermalModel) -> None:
    stream = io.StringIO()
    output = Output(listing=stream)
    view = _view(model)
    view.control.update({"TIMEN": 25.0, "MODULE": "SLCRNC", "DTIMEU": 10.0})
    run_block(view, "CALL PRTNSM(' ', 'QI', CURRENT)", library=default_library(), output=output)
    lines = stream.getvalue().split("\n")
    assert lines[0:3] == [
        "1",
        " pycanha" + " " * 63 + "Page     1",
        " 15 December  2026  03:33:02" + "REPS".rjust(53),
    ]
    assert lines[8] == "  TIMEN =     25.00      MODULE SLCRNC      DTIMEU =   10.0000"


def test_the_listing_goes_to_a_file_in_the_directory(model: ThermalModel, tmp_path: Path) -> None:
    output = Output(tmp_path)
    run_block(
        _view(model), "CALL PRTNSM(' ', 'QI', CURRENT)", library=default_library(), output=output
    )
    run_block(
        _view(model), "CALL PRTNSM(' ', 'C', CURRENT)", library=default_library(), output=output
    )
    output.close()
    text = (tmp_path / "REPS.out").read_bytes()
    assert text.count(b"\r\n1\r\n") == 1
    assert text.startswith(b"1\r\n")
    assert b"Page     2" in text


def test_a_report_without_an_output_is_refused(model: ThermalModel) -> None:
    with pytest.raises(OpsUnsupportedError):
        run_block(_view(model), "CALL PRNDTB(' ', 'T', CURRENT)", library=default_library())


def test_prndtb_refuses_a_user_table_format(model: ThermalModel) -> None:
    with pytest.raises(OpsUnsupportedError):
        _report(model, "TFORM = '(1X, I5, F8.3)'", "CALL PRNDTB(' ', 'T', CURRENT)")


@pytest.mark.parametrize(
    ("value", "kind", "width", "decimals", "text"),
    [
        (20.0, "F", 10, 2, "     20.00"),
        (-0.001, "F", 10, 2, "     -0.00"),
        (12345678.9, "F", 10, 2, "**********"),
        (12345678.9, "F", 12, 2, " 12345678.90"),
        (1234.5, "E", 10, 3, " 0.123E+04"),
        (1234.5, "ES", 10, 3, " 1.234E+03"),
        (-0.00995, "ES", 10, 2, " -9.95E-03"),
        (9.999, "ES", 9, 2, " 1.00E+01"),
        (0.0, "E", 9, 3, "0.000E+00"),
        (42.0, "I", 6, 0, "    42"),
        (math.nan, "F", 10, 2, "       NaN"),
        (-math.inf, "F", 10, 2, " -Infinity"),
    ],
)
def test_fortran_number(value: float, kind: str, width: int, decimals: int, text: str) -> None:
    assert fortran_number(value, kind, width, decimals) == text


def test_number_format_reads_format(model: ThermalModel) -> None:
    view = _view(model)
    assert number_format(view, ("F", 12, 2)) == ("F", 12, 2)
    view.control["FORMAT"] = "(1PE9.2)"
    with pytest.raises(OpsUnsupportedError):
        number_format(view, ("F", 12, 2))
    view.control["FORMAT"] = "(es10.3)"
    assert number_format(view, ("F", 12, 2)) == ("ES", 10, 3)
    view.control["FORMAT"] = "*"
    assert number_format(view, ("F", 10, 2)) == ("F", 10, 2)


def test_the_routines_are_in_the_default_library() -> None:
    assert {"PRNDTB", "PRTNSM", "PRQNOD"} <= set(default_library().names())


def test_prqnod_reads_only_the_nodes_it_prints(model: ThermalModel) -> None:
    """The view still lists node 20, which the model has no more."""
    view, output = _view(model), Output()
    model.tmm.nodes.remove_node(20)
    run_block(view, "CALL PRQNOD('#10', CURRENT)", library=default_library(), output=output)
    text = "\n".join(output.lines)
    assert "(10,30)" in text
    assert "20)" not in text


def test_prndtb_looks_up_every_name_before_it_reads_one(model: ThermalModel) -> None:
    """W10 is a number, W20 a text, and there is no W30."""
    model.tmm.parameters.add_parameter("W10", 1.0)
    model.tmm.parameters.add_parameter("W20", "ab")
    with pytest.raises(OpsRuntimeError, match="'W' is not a nodal entity of node 30"):
        _report(model, "CALL PRNDTB(' ', 'W', CURRENT)")
