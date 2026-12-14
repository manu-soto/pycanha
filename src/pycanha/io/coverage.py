"""What a reader does with each construct of a format, and what one read met.

Every model reader converts what it can and reports the rest through
:mod:`pycanha.io.diagnostics`.  That answers "what happened in this file"; it
does not answer "what does the reader do with this construct at all", nor "did
anything that changes the results go missing in this read".  This module
answers both, with one schema shared by every ESATAN reader:

* a :class:`CoverageTable` lists the constructs of a format -- procedures,
  arguments, option values, attributes, statements -- each with a
  :class:`Status`, the :class:`Effect` its loss has, the diagnostic codes that
  report it and, in words, the consequence;
* a :class:`CoverageTally` counts the constructs one read met, and where;
* a :class:`CoverageReport` joins the tallies and the diagnostics of several
  reads -- the files of one analysis -- into entries, a headline, a CSV and,
  for a caller that wants it, one :class:`CaseCoverageError` naming every
  entry that may change the results.

The effect of a construct and the consequence of losing it live here, keyed by
the row, so :class:`~pycanha.io.diagnostics.Diagnostic` stays as it is.

The geometry and analysis-file readers keep their own tables, whose statuses
are older; :func:`rows_from_status_table` and :func:`erg_rows` carry them over:
``supported`` becomes exact, ``lossy`` approximated, ``dropped`` recorded when
the reader keeps a record of it and refused when it does not, ``unsupported``
refused.  A construct read with another meaning and no diagnostic has no place
in this schema: such a row is refused by the adapter, so the gap is closed in
the reader before the table can join.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from .diagnostics import Severity
from .errors import ModelReadError

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    from .diagnostics import Diagnostic

__all__ = [
    "COLUMNS",
    "FILE_KINDS",
    "CaseCoverageError",
    "CoverageEntry",
    "CoverageReport",
    "CoverageRow",
    "CoverageTable",
    "CoverageTally",
    "Effect",
    "Status",
    "erg_rows",
    "rows_from_status_table",
]

#: The files of an ESATAN analysis: geometry, analysis file (deck), radiative
#: cases, analysis cases.
FILE_KINDS = ("erg", "d", "erk", "ere")

#: Columns of the CSV form of a table and of a report.
COLUMNS = (
    "file_kind",
    "group",
    "construct",
    "status",
    "effect",
    "codes",
    "consequence",
    "fixture",
    "note",
)

#: How many places a report keeps for each entry.
_MAX_PLACES = 3


class Status(StrEnum):
    """What the reader does with a construct."""

    EXACT = "exact"
    """Read with the meaning it has in the source tool."""

    APPROXIMATED = "approximated"
    """Read, with a difference a diagnostic names."""

    RECORDED = "recorded"
    """Kept as a record with its values, not applied."""

    REFUSED = "refused"
    """Not read; a diagnostic names it."""

    NOT_APPLICABLE = "n/a"
    """Has no meaning for the result (a report, a comment, a log option)."""


class Effect(StrEnum):
    """What the result loses when the construct is not read exactly."""

    NONE = "none"
    """Nothing: the result is the same."""

    OUTPUT = "output"
    """A report, a name or a file differs; the numbers do not."""

    RESULTS = "results"
    """The numbers may differ beyond the source tool's own scatter."""


#: The statuses that leave something out of the result.
_LOSSY = frozenset({Status.APPROXIMATED, Status.RECORDED, Status.REFUSED})

_SEVERITY_ORDER = (Severity.INFO, Severity.WARNING, Severity.UNSUPPORTED, Severity.ERROR)


@dataclass(frozen=True, kw_only=True)
class CoverageRow:
    """One construct of a format, and what the reader does with it."""

    file_kind: str
    group: str
    construct: str
    status: Status
    codes: tuple[str, ...] = ()
    effect: Effect = Effect.NONE
    consequence: str = ""
    fixture: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if self.file_kind not in FILE_KINDS:
            msg = f"{self.construct}: file kind {self.file_kind!r} is not one of {FILE_KINDS}"
            raise ValueError(msg)
        if self.status not in _LOSSY and self.effect is not Effect.NONE:
            msg = f"{self.construct}: a construct read {self.status.value} has no effect to state"
            raise ValueError(msg)
        if self.effect is not Effect.NONE and not self.consequence:
            msg = f"{self.construct}: an effect on the {self.effect.value} needs its consequence"
            raise ValueError(msg)

    def as_dict(self) -> dict[str, str]:
        """The row as CSV fields."""
        return {
            "file_kind": self.file_kind,
            "group": self.group,
            "construct": self.construct,
            "status": self.status.value,
            "effect": self.effect.value,
            "codes": " ".join(self.codes),
            "consequence": self.consequence,
            "fixture": self.fixture,
            "note": self.note,
        }


class CoverageTable:
    """The rows of one or more formats, unique by file kind and construct."""

    def __init__(self, rows: Iterable[CoverageRow]) -> None:
        self._rows: dict[tuple[str, str], CoverageRow] = {}
        self._by_code: dict[str, list[CoverageRow]] = {}
        for row in rows:
            key = (row.file_kind, row.construct)
            if key in self._rows:
                msg = f"{row.file_kind}: construct {row.construct!r} has two rows"
                raise ValueError(msg)
            self._rows[key] = row
            for code in row.codes:
                self._by_code.setdefault(code, []).append(row)

    def __iter__(self) -> Iterator[CoverageRow]:
        return iter(self._rows.values())

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, key: object) -> bool:
        return key in self._rows

    def row(self, file_kind: str, construct: str) -> CoverageRow:
        """The row of *construct*; raises :class:`KeyError` when it has none."""
        return self._rows[(file_kind, construct)]

    def rows_for_code(self, code: str) -> Sequence[CoverageRow]:
        """Every row a diagnostic *code* reports, in table order."""
        return tuple(self._by_code.get(code, ()))

    def codes(self) -> set[str]:
        """Every code a row names."""
        return set(self._by_code)

    def to_csv(self, columns: Sequence[str] = COLUMNS) -> str:
        """The table as CSV, in table order."""
        return _csv((row.as_dict() for row in self), columns)


class CoverageTally:
    """The constructs of one file kind that one read met, with where.

    A reader calls :meth:`met` for every construct it reads, the refused ones
    included, so the report counts what the file holds and not only what went
    wrong.  A construct without a row is kept in :attr:`unknown`: a reader
    meeting one is a gap in its table, which the table's census test catches.
    """

    def __init__(self, table: CoverageTable, file_kind: str) -> None:
        if file_kind not in FILE_KINDS:
            msg = f"file kind {file_kind!r} is not one of {FILE_KINDS}"
            raise ValueError(msg)
        self.table = table
        self.file_kind = file_kind
        self.counts: Counter[str] = Counter()
        self.places: dict[str, list[str]] = {}
        self.unknown: Counter[str] = Counter()

    def met(self, construct: str, *, source: str = "", line: int = 0) -> None:
        """Count one occurrence of *construct* at *source*:*line*."""
        if (self.file_kind, construct) not in self.table:
            self.unknown[construct] += 1
            return
        self.counts[construct] += 1
        places = self.places.setdefault(construct, [])
        if len(places) < _MAX_PLACES:
            places.append(_place(source, line))


@dataclass(frozen=True, kw_only=True)
class CoverageEntry:
    """A construct one or more reads met: its row, how often, where, how badly."""

    row: CoverageRow | None
    """None for a diagnostic whose code no row names."""

    count: int
    where: tuple[str, ...] = ()
    """The first places met, as ``file:line``."""

    codes: tuple[str, ...] = ()
    """The diagnostic codes reported for it."""

    severity: Severity | None = None
    """The worst severity reported for it; None when nothing was."""

    @property
    def construct(self) -> str:
        """The construct, or the code when no row names it."""
        return self.row.construct if self.row is not None else ", ".join(self.codes)

    @property
    def status(self) -> Status:
        """The row's status; a code without a row counts as refused."""
        return self.row.status if self.row is not None else Status.REFUSED

    @property
    def effect(self) -> Effect:
        """The row's effect; a code without a row counts as changing the results."""
        return self.row.effect if self.row is not None else Effect.RESULTS

    def describe(self) -> str:
        """One line: the construct, status, effect, count and first place."""
        place = f" (first at {self.where[0]})" if self.where else ""
        kind = f"{self.row.file_kind}: " if self.row is not None else ""
        consequence = f"; {self.row.consequence}" if self.row and self.row.consequence else ""
        return (
            f"{kind}{self.construct} -- {self.status.value}, effect on the "
            f"{self.effect.value}, x{self.count}{place}{consequence}"
        )


class CaseCoverageError(ModelReadError):
    """Raised when a read lost something that may change the results.

    Lists every such entry at once, so one run says everything a caller has to
    accept (``allow``) or fix.
    """

    def __init__(self, entries: Sequence[CoverageEntry], *, name: str = "") -> None:
        self.entries = tuple(entries)
        head = f"{name}: " if name else ""
        lines = "\n".join(f"  {entry.describe()}" for entry in self.entries)
        super().__init__(
            f"{head}{len(self.entries)} construct(s) read with an effect on the results:\n{lines}"
        )


class CoverageReport:
    """The coverage of one analysis: the files read for it, joined.

    :meth:`add` takes one read -- its diagnostics and, when the reader keeps
    one, its tally.  A diagnostic is charged to a row its read tallied with
    that code; failing that, to the first row naming the code; failing that,
    it is an entry of its own, refused, with an effect on the results.
    """

    def __init__(self, table: CoverageTable, *, name: str = "") -> None:
        self.table = table
        self.name = name
        self._counts: Counter[tuple[str, str]] = Counter()
        self._places: dict[tuple[str, str], list[str]] = {}
        self._codes: dict[tuple[str, str], dict[str, None]] = {}
        self._severity: dict[tuple[str, str], Severity] = {}
        self._unmapped: dict[str, list[Diagnostic]] = {}

    def add(
        self,
        diagnostics: Iterable[Diagnostic],
        tally: CoverageTally | None = None,
        *,
        file_kind: str,
    ) -> None:
        """Join one read of a *file_kind* file."""
        tallied: set[str] = set()
        if tally is not None:
            if tally.file_kind != file_kind:
                msg = f"a tally of {tally.file_kind} files cannot join a read of {file_kind}"
                raise ValueError(msg)
            for construct, count in tally.counts.items():
                key = (file_kind, construct)
                self._counts[key] += count
                self._extend_places(key, tally.places.get(construct, ()))
                tallied.add(construct)
        for diagnostic in diagnostics:
            self._charge(diagnostic, file_kind, tallied)

    def _charge(self, diagnostic: Diagnostic, file_kind: str, tallied: set[str]) -> None:
        rows = [
            row for row in self.table.rows_for_code(diagnostic.code) if row.file_kind == file_kind
        ]
        if not rows:
            self._unmapped.setdefault(diagnostic.code, []).append(diagnostic)
            return
        row = next((row for row in rows if row.construct in tallied), rows[0])
        key = (file_kind, row.construct)
        if row.construct not in tallied:
            # Only the diagnostic says the construct was met.
            self._counts[key] += 1
            self._extend_places(key, (_place(diagnostic.source, diagnostic.line),))
        self._codes.setdefault(key, {})[diagnostic.code] = None
        self._severity[key] = _worse(self._severity.get(key), diagnostic.severity)

    def _extend_places(self, key: tuple[str, str], places: Iterable[str]) -> None:
        kept = self._places.setdefault(key, [])
        for place in places:
            if len(kept) < _MAX_PLACES:
                kept.append(place)

    @property
    def entries(self) -> list[CoverageEntry]:
        """Every construct met, in table order, then the codes no row names."""
        out = [
            CoverageEntry(
                row=row,
                count=self._counts[key],
                where=tuple(self._places.get(key, ())),
                codes=tuple(self._codes.get(key, {})),
                severity=self._severity.get(key),
            )
            for row in self.table
            if self._counts[key := (row.file_kind, row.construct)]
        ]
        for code, found in self._unmapped.items():
            worst: Severity | None = None
            for diagnostic in found:
                worst = _worse(worst, diagnostic.severity)
            out.append(
                CoverageEntry(
                    row=None,
                    count=len(found),
                    where=tuple(_place(d.source, d.line) for d in found[:_MAX_PLACES]),
                    codes=(code,),
                    severity=worst,
                )
            )
        return out

    def headline(self) -> str:
        """``Load ESATAN case X -- 41 exact, 3 approximated, 1 refused``."""
        counts = Counter(entry.status for entry in self.entries)
        parts = [f"{counts[status]} {status.value}" for status in Status if counts[status]]
        errors = sum(entry.severity is Severity.ERROR for entry in self.entries)
        if errors:
            parts.append(f"{errors} with errors")
        what = f"Load ESATAN case {self.name}" if self.name else "Load ESATAN case"
        return f"{what} -- {', '.join(parts) if parts else 'nothing read'}"

    def serious(self, allow: Collection[str] = ()) -> list[CoverageEntry]:
        """The entries that may change the results, less those *allow* names.

        That is every entry with an effect on the results whose status leaves
        something out, every diagnostic no row names at a severity above a
        warning, and every entry reported as an error, whatever its row says: a
        construct read exactly may still be refused whole, as the source tool
        refuses it, and the result then lacks it.  *allow* holds codes or
        constructs.
        """
        allowed = set(allow)
        out = []
        for entry in self.entries:
            if entry.severity is Severity.ERROR:
                pass
            elif entry.row is None:
                if entry.severity is not Severity.UNSUPPORTED:
                    continue
            elif entry.effect is not Effect.RESULTS or entry.status not in _LOSSY:
                continue
            if entry.construct in allowed or allowed.intersection(entry.codes):
                continue
            out.append(entry)
        return out

    def raise_if_serious(self, allow: Collection[str] = ()) -> None:
        """Raise one :class:`CaseCoverageError` listing :meth:`serious`, if any."""
        serious = self.serious(allow)
        if serious:
            raise CaseCoverageError(serious, name=self.name)

    def to_csv(self) -> str:
        """The entries as CSV: the row's columns, then count, codes met and places."""
        records = []
        for entry in self.entries:
            fields = (
                entry.row.as_dict()
                if entry.row is not None
                else {
                    "construct": entry.construct,
                    "status": entry.status.value,
                    "effect": entry.effect.value,
                }
            )
            fields = {
                **fields,
                "count": str(entry.count),
                "codes": " ".join(entry.codes),
                "where": " ".join(entry.where),
            }
            records.append(fields)
        return _csv(records, (*COLUMNS, "count", "where"))


# -- adapters for the older tables -------------------------------------------


class StatusRow(Protocol):
    """A row of a table that predates this schema (geometry, analysis file)."""

    @property
    def construct(self) -> str:
        """The construct the row is about."""
        ...

    @property
    def pycanha_status(self) -> str:
        """supported, lossy, dropped, unsupported, n/a or ignored."""
        ...

    @property
    def note(self) -> str:
        """What the row says about it."""
        ...


#: The statuses of the older tables that map without a choice.
_FROM_STATUS = {
    "supported": Status.EXACT,
    "lossy": Status.APPROXIMATED,
    "unsupported": Status.REFUSED,
    "n/a": Status.NOT_APPLICABLE,
}


def rows_from_status_table(
    rows: Iterable[StatusRow],
    *,
    file_kind: str,
    recorded: Collection[str] = (),
    effects: Mapping[str, Effect] | None = None,
    consequences: Mapping[str, str] | None = None,
) -> list[CoverageRow]:
    """Carry rows of an older table into this schema.

    ``dropped`` and ``unsupported`` become recorded for a construct in
    *recorded* (the reader keeps a record of it, unapplied) and refused
    otherwise.  A construct that leaves
    something out is taken to change the results unless *effects* says
    otherwise.  The row's group is its ``kind`` or ``block``, its codes its
    ``code``, when it has them.  A row ``ignored`` -- read with another
    meaning, or skipped, with no diagnostic -- raises :class:`ValueError`.
    """
    effects = {} if effects is None else effects
    consequences = {} if consequences is None else consequences
    rows = list(rows)
    ignored = [row.construct for row in rows if row.pycanha_status == "ignored"]
    if ignored:
        msg = (
            f"{len(ignored)} {file_kind} construct(s) are read without a diagnostic: "
            + "; ".join(ignored)
        )
        raise ValueError(msg)
    out = []
    for row in rows:
        if row.pycanha_status in ("dropped", "unsupported") and row.construct in recorded:
            status = Status.RECORDED
        elif row.pycanha_status == "dropped":
            status = Status.REFUSED
        else:
            status = _FROM_STATUS[row.pycanha_status]
        effect = effects.get(row.construct, Effect.RESULTS if status in _LOSSY else Effect.NONE)
        consequence = ""
        if effect is not Effect.NONE:
            consequence = consequences.get(row.construct, row.note or "not read as written")
        code = str(getattr(row, "code", "") or "")
        out.append(
            CoverageRow(
                file_kind=file_kind,
                group=str(getattr(row, "kind", "") or getattr(row, "block", "") or ""),
                construct=row.construct,
                status=status,
                codes=(code,) if code else (),
                effect=effect,
                consequence=consequence,
                fixture=str(getattr(row, "fixture", "") or ""),
                note=row.note,
            )
        )
    return out


#: Geometry constructs the reader keeps as records, unapplied (see
#: :mod:`pycanha.io.esatan.geometry.deferred`).
_ERG_RECORDED = frozenset(
    {
        "label1 / label2",
        "criticality1 / criticality2",
        "model1 / model2 (sub-model)",
        "through_cond / conductance / emittance",
        "PROPERTY / DEFINE_PROPERTY",
        "GROUP",
        "DEFINE_CONDUCTIVE_INTERFACE",
        "DEFINE_CONTACT_ZONE",
        "CONDUCTIVE_CONDUCTOR",
        "TOTAL_AREA_HEAT_LOAD / TEMPERATURE / ...",
        "DEFINE_CAPACITANCE_OVERRIDE",
    }
)


def erg_rows(fixtures: Path | None = None) -> list[CoverageRow]:
    """The geometry reader's table in this schema (see :func:`rows_from_status_table`)."""
    from .esatan.geometry.coverage import rows  # noqa: PLC0415 -- imports the compiled core

    return rows_from_status_table(rows(fixtures), file_kind="erg", recorded=_ERG_RECORDED)


# -- helpers ------------------------------------------------------------------


def _place(source: str, line: int) -> str:
    return f"{source}:{line}" if source else f"line {line}"


def _worse(current: Severity | None, other: Severity) -> Severity:
    if current is None:
        return other
    return max(current, other, key=_SEVERITY_ORDER.index)


def _csv(records: Iterable[Mapping[str, str]], columns: Sequence[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=list(columns), lineterminator="\n", extrasaction="ignore"
    )
    writer.writeheader()
    for record in records:
        writer.writerow({column: record.get(column, "") for column in columns})
    return buffer.getvalue()
