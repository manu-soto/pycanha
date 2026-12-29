"""Where operations blocks write: the listing and files.

ESATAN's output routines print reports to the run's listing (``PRNDTB``,
``PRTNSM``, ``PRQNOD``...) and write files beside it (``PRNCSV``,
``SAVET``, ``DMPTMD``).  An :class:`Output` given to the
:class:`~.interpreter.Interpreter` (or to :class:`~.run.OpsRun`) is that
place: ``directory`` holds the files, and the listing goes to ``listing`` (a
text stream) or, when none is given, to ``<directory>/<model name>.out``;
with neither, the listing is kept in :attr:`Output.lines`.  A routine that
writes a file refuses to run without a directory.  A file a routine reads is
taken from ``directory`` or, when it is not there, from ``read_from``.

Each report starts a page, as in ESATAN's listing: a line ``1`` (Fortran
carriage control), a title line with the page number, the date, time and
model name, the solution time ``TIMEN`` (and the solver's ``MODULE`` and
``DTIMEU`` when a solver has set them), then the report.  The title reads
``pycanha`` where ESATAN's names its release, and the smallest-capacitance
line ESATAN adds during a solution is not written.

:func:`fortran_number` writes a number as a Fortran ``F``, ``E``, ``ES`` or
``I`` edit descriptor does (asterisks when it does not fit), and
:func:`number_format` reads the control constant ``FORMAT`` (``'(F10.4)'``)
that ESATAN's reports other than ``PRNDTB`` use.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

from .errors import OpsRuntimeError, OpsUnsupportedError
from .storage import Ref

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from .model import ModelView

__all__ = ["Output", "fortran_number", "number_format"]

#: Width of a listing line after the carriage-control column.
LINE_WIDTH = 80

_MONTHS = (
    *("January", "February", "March", "April", "May", "June", "July"),
    *("August", "September", "October", "November", "December"),
)
_FORMAT_RE = re.compile(r"\(\s*(F|E|ES)\s*([0-9]+)\s*\.\s*([0-9]+)\s*\)", re.IGNORECASE)


def fortran_number(value: float, kind: str, width: int, decimals: int = 0) -> str:
    """``value`` written with the edit descriptor ``kind`` (``F``, ``E``,
    ``ES`` or ``I``) of ``width`` and ``decimals``, right-justified; a field of
    asterisks when it does not fit, as Fortran writes it."""
    if math.isnan(value):
        text = "NaN"
    elif math.isinf(value):
        text = ("-" if value < 0 else "") + ("Infinity" if width >= 9 else "Inf")
    elif kind == "I":
        text = str(int(value))
    elif kind == "F":
        text = f"{value:.{decimals}f}"
    else:
        text = _exponent(value, decimals, scientific=kind == "ES")
        if len(text) > width:  # Fortran drops the optional zero before the point first
            text = text.replace("0.", ".", 1) if text.lstrip("-").startswith("0.") else text
    return text.rjust(width) if len(text) <= width else "*" * width


def _exponent(value: float, decimals: int, *, scientific: bool) -> str:
    """``d.dddE+xx`` (``ES``) or ``0.ddddE+xx`` (``E``), correctly rounded."""
    if scientific:
        mantissa, exponent = f"{value:.{decimals}E}".split("E")
        return f"{mantissa}E{int(exponent):+03d}"
    if value == 0.0 or decimals == 0:
        return f"0.{'0' * decimals}E+00"
    mantissa, exponent = f"{abs(value):.{decimals - 1}E}".split("E")
    sign = "-" if value < 0 else ""
    return f"{sign}0.{mantissa.replace('.', '')}E{int(exponent) + 1:+03d}"


def number_format(view: ModelView | None, default: tuple[str, int, int]) -> tuple[str, int, int]:
    """The edit descriptor the control constant ``FORMAT`` sets, or
    ``default`` when it is unset, blank or ``'*'``; other descriptors than
    ``Fw.d``, ``Ew.d`` and ``ESw.d`` are refused by name."""
    text = _control_text(view, "FORMAT")
    if not text or text == "*":
        return default
    match = _FORMAT_RE.fullmatch(text)
    if match is None:
        raise OpsUnsupportedError(
            f"FORMAT {text}", f"FORMAT = {text!r} is not an F, E or ES format"
        )
    kind, width, decimals = match.groups()
    return kind.upper(), int(width), int(decimals)


def _control_text(view: ModelView | None, name: str) -> str:
    if view is None:
        return ""
    found = view.lookup(name)
    if not isinstance(found, Ref):
        return ""
    try:
        return str(found.get()).strip()
    except OpsRuntimeError as error:
        if error.code != "OPS_UNDEFINED":
            raise
        return ""


def _control_number(view: ModelView | None, name: str) -> float | None:
    if view is None:
        return None
    found = view.lookup(name)
    if not isinstance(found, Ref):
        return None
    try:
        return float(found.get())
    except OpsRuntimeError as error:
        if error.code != "OPS_UNDEFINED":
            raise
        return None


class Output:
    """The listing and the folder an interpreter's output routines write to."""

    def __init__(
        self,
        directory: str | Path | None = None,
        *,
        listing: TextIO | None = None,
        listing_name: str | None = None,
        read_from: str | Path | None = None,
    ) -> None:
        self.directory = Path(directory) if directory is not None else None
        self.read_from = Path(read_from) if read_from is not None else None
        self.listing_name = listing_name
        self.lines: list[str] = []
        self.page = 0
        #: Files a routine has started in this run (``PRNCSV`` headings).
        self.started: set[Path] = set()
        #: Per TMD basename: the number of its current file and the last time dumped.
        self.dumps: dict[str, tuple[int, float]] = {}
        self._stream = listing
        self._owned: TextIO | None = None

    def file(self, name: str, routine: str) -> Path:
        """The path of a file ``routine`` writes, in :attr:`directory`."""
        if self.directory is None:
            raise OpsUnsupportedError(
                "file output without a directory",
                f"{routine} writes {name!r}: give the interpreter an Output with a directory",
            )
        self.directory.mkdir(parents=True, exist_ok=True)
        return self.directory / name

    def existing(self, name: str, routine: str) -> Path | None:
        """The path of a file ``routine`` reads; ``None`` when there is none."""
        own = self.file(name, routine)
        beside = None if self.read_from is None else self.read_from / name
        return next((p for p in (own, beside) if p is not None and p.exists()), None)

    def report(self, lines: Sequence[str], view: ModelView | None, now: datetime) -> None:
        """Write one report on a new page of the listing."""
        self.page += 1
        name = str(getattr(view, "name", "") or "")
        self._write([*self._header(name, view, now), *lines], name)

    def close(self) -> None:
        """Close the listing file this output opened, if any."""
        if self._owned is not None:
            self._owned.close()
            self._owned = None

    def _header(self, name: str, view: ModelView | None, now: datetime) -> list[str]:
        date = f"{now.day:2d} {_MONTHS[now.month - 1]:<9} {now.year}"
        stamp = f" {date}  {now.strftime('%H:%M:%S')}"
        timen = _control_number(view, "TIMEN")
        solution = "  TIMEN =" + fortran_number(timen or 0.0, "F", 10, 2)
        module = _control_text(view, "MODULE")
        if module:
            step = _control_number(view, "DTIMEU") or 0.0
            solution += f"      MODULE {module:<6}      DTIMEU =" + fortran_number(step, "F", 10, 4)
        title = f" {'pycanha':<70}Page{self.page:6d}"
        return [
            "1",
            title,
            stamp + name.rjust(LINE_WIDTH + 1 - len(stamp)),
            *[""] * 5,
            solution,
            "",
            "",
        ]

    def _write(self, lines: Sequence[str], name: str) -> None:
        stream = self._stream
        if stream is None and self.directory is not None:
            if self._owned is None:
                self.directory.mkdir(parents=True, exist_ok=True)
                target = self.directory / (self.listing_name or f"{name or 'ops'}.out")
                self._owned = target.open("a", encoding="latin-1", newline="\r\n")
            stream = self._owned
        if stream is None:
            self.lines.extend(lines)
            return
        stream.write("\n".join(lines) + "\n")
        stream.flush()
