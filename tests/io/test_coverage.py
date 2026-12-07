"""The shared coverage schema: tables, tallies, reports and the strict error."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

import pytest

from pycanha.io.coverage import (
    CaseCoverageError,
    CoverageReport,
    CoverageRow,
    CoverageTable,
    CoverageTally,
    Effect,
    Status,
    erg_rows,
    rows_from_status_table,
)
from pycanha.io.diagnostics import Diagnostic, Severity


def table() -> CoverageTable:
    return CoverageTable(
        [
            CoverageRow(file_kind="erk", group="case", construct="title", status=Status.EXACT),
            CoverageRow(
                file_kind="erk",
                group="accuracy",
                construct="extinct",
                status=Status.APPROXIMATED,
                codes=("ERK_EXTINCTION",),
                effect=Effect.RESULTS,
                consequence="rays end by another rule",
            ),
            CoverageRow(
                file_kind="erk",
                group="accuracy",
                construct="seed",
                status=Status.APPROXIMATED,
                codes=("ERK_SEED",),
                effect=Effect.NONE,
            ),
            CoverageRow(
                file_kind="erk",
                group="case",
                construct="description",
                status=Status.REFUSED,
                codes=("ERK_TEXT",),
                effect=Effect.OUTPUT,
                consequence="the description is not kept",
            ),
            CoverageRow(
                file_kind="erk",
                group="case",
                construct="label",
                status=Status.REFUSED,
                codes=("ERK_TEXT",),
                effect=Effect.OUTPUT,
                consequence="the label is not kept",
            ),
            CoverageRow(
                file_kind="ere",
                group="analysis",
                construct="environment_temperature",
                status=Status.RECORDED,
                codes=("ERE_ENVIRONMENT",),
                effect=Effect.RESULTS,
                consequence="the environment node keeps its default",
            ),
        ]
    )


def diagnostic(code: str, severity: Severity = Severity.WARNING, line: int = 7) -> Diagnostic:
    return Diagnostic(severity=severity, code=code, message="m", source="case.erk", line=line)


def two_reads() -> CoverageReport:
    """An .erk read with a tally and an .ere read with diagnostics only."""
    rows = table()
    tally = CoverageTally(rows, "erk")
    tally.met("title", source="case.erk", line=3)
    tally.met("title", source="case.erk", line=9)
    tally.met("extinct", source="case.erk", line=12)
    tally.met("seed", source="case.erk", line=13)
    report = CoverageReport(rows, name="HOT")
    report.add([diagnostic("ERK_EXTINCTION", line=12)], tally, file_kind="erk")
    report.add([diagnostic("ERE_ENVIRONMENT", Severity.UNSUPPORTED, 40)], file_kind="ere")
    return report


def test_a_report_joins_the_reads_of_two_files() -> None:
    report = two_reads()
    found = {entry.construct: entry for entry in report.entries}
    assert set(found) == {"title", "extinct", "seed", "environment_temperature"}
    assert found["title"].count == 2
    assert found["title"].where == ("case.erk:3", "case.erk:9")
    assert found["extinct"].codes == ("ERK_EXTINCTION",)
    assert found["extinct"].severity is Severity.WARNING
    assert found["environment_temperature"].count == 1
    assert found["environment_temperature"].where == ("case.erk:40",)
    assert report.headline() == "Load ESATAN case HOT -- 1 exact, 2 approximated, 1 recorded"


def test_strict_lists_every_entry_that_changes_the_results_at_once() -> None:
    report = two_reads()
    with pytest.raises(CaseCoverageError) as raised:
        report.raise_if_serious()
    assert [entry.construct for entry in raised.value.entries] == [
        "extinct",
        "environment_temperature",
    ]
    assert "2 construct(s)" in str(raised.value)
    assert "rays end by another rule" in str(raised.value)


@pytest.mark.parametrize("allowed", ["ERK_EXTINCTION", "extinct"])
def test_allow_takes_a_code_or_a_construct(allowed: str) -> None:
    report = two_reads()
    assert [entry.construct for entry in report.serious([allowed])] == ["environment_temperature"]
    report.raise_if_serious([allowed, "ERE_ENVIRONMENT"])


def test_a_code_no_row_names_is_an_entry_of_its_own() -> None:
    report = CoverageReport(table())
    report.add(
        [diagnostic("ERK_NEW", Severity.ERROR), diagnostic("ERK_NOTE", Severity.INFO)],
        file_kind="erk",
    )
    entries = {entry.construct: entry for entry in report.entries}
    assert entries["ERK_NEW"].row is None
    assert entries["ERK_NEW"].status is Status.REFUSED
    assert [entry.construct for entry in report.serious()] == ["ERK_NEW"]


def test_a_shared_code_is_charged_to_the_construct_the_read_met() -> None:
    rows = table()
    tally = CoverageTally(rows, "erk")
    tally.met("label", line=5)
    report = CoverageReport(rows)
    report.add([diagnostic("ERK_TEXT", line=5)], tally, file_kind="erk")
    assert [(entry.construct, entry.codes) for entry in report.entries] == [
        ("label", ("ERK_TEXT",))
    ]
    untallied = CoverageReport(rows)
    untallied.add([diagnostic("ERK_TEXT")], file_kind="erk")
    assert [entry.construct for entry in untallied.entries] == ["description"]


def test_a_tally_keeps_a_construct_without_a_row_apart() -> None:
    tally = CoverageTally(table(), "erk")
    tally.met("no_such_argument", line=2)
    assert tally.unknown == {"no_such_argument": 1}
    assert not tally.counts


def test_a_tally_of_one_kind_cannot_join_a_read_of_another() -> None:
    with pytest.raises(ValueError, match="cannot join"):
        CoverageReport(table()).add([], CoverageTally(table(), "erk"), file_kind="ere")


def test_the_csv_names_every_entry_with_its_count() -> None:
    records = list(csv.DictReader(io.StringIO(two_reads().to_csv())))
    assert [record["construct"] for record in records][:2] == ["title", "extinct"]
    assert records[0]["count"] == "2"
    assert records[1]["effect"] == "results"
    table_records = list(csv.DictReader(io.StringIO(table().to_csv())))
    assert len(table_records) == len(table())


@pytest.mark.parametrize(
    ("status", "effect", "consequence", "message"),
    [
        (Status.EXACT, Effect.RESULTS, "x", "no effect to state"),
        (Status.REFUSED, Effect.RESULTS, "", "needs its consequence"),
    ],
)
def test_a_row_states_its_effect_consistently(
    status: Status, effect: Effect, consequence: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        CoverageRow(
            file_kind="erk",
            group="g",
            construct="c",
            status=status,
            effect=effect,
            consequence=consequence,
        )


def test_a_construct_has_one_row_per_file_kind() -> None:
    row = CoverageRow(file_kind="erk", group="g", construct="c", status=Status.EXACT)
    with pytest.raises(ValueError, match="two rows"):
        CoverageTable([row, row])


@dataclass(frozen=True)
class OldRow:
    """A row shaped like the analysis-file table's."""

    construct: str
    block: str
    pycanha_status: str
    code: str = ""
    note: str = ""


def test_an_older_table_is_carried_over_status_by_status() -> None:
    rows = rows_from_status_table(
        [
            OldRow("a", "$NODES", "supported"),
            OldRow("b", "$NODES", "lossy", "DECK_B", "half of it"),
            OldRow("c", "$CONSTANTS", "dropped", "DECK_C", "skipped"),
            OldRow("d", "$CONSTANTS", "dropped", "DECK_D", "kept aside"),
            OldRow("e", "header", "unsupported"),
            OldRow("f", "header", "n/a"),
        ],
        file_kind="d",
        recorded={"d"},
        effects={"c": Effect.OUTPUT},
    )
    found = {row.construct: row for row in rows}
    assert {name: row.status for name, row in found.items()} == {
        "a": Status.EXACT,
        "b": Status.APPROXIMATED,
        "c": Status.REFUSED,
        "d": Status.RECORDED,
        "e": Status.REFUSED,
        "f": Status.NOT_APPLICABLE,
    }
    assert found["b"].codes == ("DECK_B",)
    assert found["b"].group == "$NODES"
    assert found["b"].effect is Effect.RESULTS
    assert found["b"].consequence == "half of it"
    assert found["c"].effect is Effect.OUTPUT
    assert found["a"].effect is Effect.NONE
    assert found["e"].consequence == "not read as written"


def test_a_construct_read_without_a_diagnostic_cannot_join() -> None:
    with pytest.raises(ValueError, match="without a diagnostic: g"):
        rows_from_status_table([OldRow("g", "any", "ignored")], file_kind="d")


def test_the_geometry_table_joins_whole() -> None:
    rows = erg_rows()
    assert rows
    assert {row.file_kind for row in rows} == {"erg"}
    statuses = {row.construct: row.status for row in rows}
    assert statuses["SHELL_SCS_DISC"] is Status.EXACT
    assert statuses["label1 / label2"] is Status.RECORDED
    assert statuses["GROUP"] is Status.RECORDED
    assert statuses["user-defined procedure"] is Status.REFUSED
    assert statuses["sense on a non-cutter"] is Status.NOT_APPLICABLE
    CoverageTable(rows)


def test_an_error_is_serious_even_on_a_row_read_exactly() -> None:
    """A construct read exactly can still be refused whole; strict must not pass it."""
    rows = CoverageTable(
        [
            CoverageRow(
                file_kind="erk",
                group="binding",
                construct="INTEGER given for a REAL",
                status=Status.EXACT,
                codes=("ERK_INTEGER_FOR_REAL",),
            )
        ]
    )
    report = CoverageReport(rows, name="X")
    report.add([diagnostic("ERK_INTEGER_FOR_REAL", Severity.ERROR)], file_kind="erk")
    assert [entry.construct for entry in report.serious()] == ["INTEGER given for a REAL"]
    assert report.headline() == "Load ESATAN case X -- 1 exact, 1 with errors"
    with pytest.raises(CaseCoverageError):
        report.raise_if_serious()
    report.raise_if_serious(["ERK_INTEGER_FOR_REAL"])
