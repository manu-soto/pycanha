"""Orbits from two-line element sets (TLE), the format of the public catalogue of satellites.

The elements are means of the SGP4 theory and only SGP4 turns them into
positions: read as Keplerian elements they miss by many kilometres. The
propagation is that of the ``sgp4`` package, an optional dependency
(``pip install pycanha[tle]``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ._dates import CENTURY, Instant
from ._frames import to_j2000
from .orbits import Ephemeris

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["TwoLineElements", "read_tle"]

_DAY_S = 86400.0
#: The columns read here; SGP4 reads the others.
_LINE_1 = re.compile(
    r"1 (?P<satellite>[ 0-9A-Z]{5}).{11}(?P<year>\d\d)(?P<day>[ \d]{3}\.\d{8}) .{36}"
)
_LINE_2 = re.compile(
    r"2 (?P<satellite>[ 0-9A-Z]{5}) [ \d.]{8} [ \d.]{8} [ \d]{7} [ \d.]{8} [ \d.]{8} "
    r"(?P<revolutions>[ \d]\d\.\d{8})[ \d]{5}\d"
)


@dataclass(frozen=True)
class TwoLineElements:
    """One element set: its two lines of 69 characters, and the satellite's name if known.

    The lines are checked, with their checksums. :attr:`epoch` is the UTC date
    of the elements, from 1972 on, and :attr:`period` the time of one revolution [s] at their
    mean motion.
    """

    line1: str
    line2: str
    name: str = ""
    epoch: str = field(init=False)
    period: float = field(init=False)

    def __post_init__(self) -> None:
        found = [_checked(_LINE_1, self.line1), _checked(_LINE_2, self.line2)]
        if found[0]["satellite"] != found[1]["satellite"]:
            msg = (
                "the two lines are of different satellites, "
                f"{found[0]['satellite']} and {found[1]['satellite']}"
            )
            raise ValueError(msg)
        # Two digits of the year, from 1957 to 2056, and the day of the year from 1.
        year = int(found[0]["year"])
        whole, part = divmod(float(found[0]["day"]), 1.0)
        revolutions = float(found[1]["revolutions"])
        if not 1.0 <= whole <= 366.0 or not revolutions > 0.0:
            msg = (
                f"no day {whole:g} of a year, or {revolutions:g} revolutions a day: {self.line1!r}"
            )
            raise ValueError(msg)
        first = date(year + (1900 if year >= 57 else 2000), 1, 1).toordinal()
        instant = Instant.at(first + int(whole) - 1, round(part * _DAY_S, 6))
        object.__setattr__(self, "epoch", instant.utc_text())
        object.__setattr__(self, "period", _DAY_S / revolutions)

    def ephemeris(self, times: ArrayLike, *, epoch: str | None = None) -> Ephemeris:
        """The orbit at the given clock times [s], by SGP4, on J2000 axes.

        Time 0 of the clock is the UTC date ``epoch``, or that of the elements.
        Between the times, the orbit is interpolated: keep them within some
        degrees of orbit, a minute or two in a low one.

        SGP4 is within about 1 km near the date of the elements and drifts along
        the orbit away from it, the faster the lower the orbit: on the ISS, 3 to
        7 km after two days and 20 to 35 km after five. It knows of no manoeuvre:
        use elements of the days studied.

        Raises :class:`ImportError` without the ``sgp4`` package, and
        :class:`ValueError` where the theory breaks down, as after a re-entry.
        """
        try:
            from sgp4.api import SGP4_ERRORS, Satrec  # noqa: PLC0415 - an optional dependency
        except ImportError as error:
            msg = "an orbit from a TLE needs the sgp4 package: pip install pycanha[tle]"
            raise ImportError(msg) from error
        time = np.atleast_1d(np.asarray(times, dtype=np.float64))
        of_elements = Instant.from_text(self.epoch)
        zero = of_elements if epoch is None else Instant.from_text(epoch)
        # SGP4 counts days from the elements' own, not UTC dates: no leap seconds in between.
        since = time + zero.seconds_since(of_elements)
        satellite = Satrec.twoline2rv(self.line1, self.line2)
        failed, position, velocity = satellite.sgp4_array(
            np.full(time.shape, satellite.jdsatepoch), satellite.jdsatepochF + since / _DAY_S
        )
        if failed.any():
            first = int(np.argmax(failed != 0))
            msg = f"SGP4 fails at time {time[first]:g} s: {SGP4_ERRORS[int(failed[first])]}"
            raise ValueError(msg)
        turn = to_j2000("TEME", zero.centuries + time / CENTURY)
        return Ephemeris(
            time=time,
            position=np.einsum("nij,nj->ni", turn, position) * 1.0e3,
            velocity=np.einsum("nij,nj->ni", turn, velocity) * 1.0e3,
            epoch=zero.utc_text(),
        )


def read_tle(path: str | Path) -> tuple[TwoLineElements, ...]:
    """The element sets in a file, of two lines each or of three with the name before them.

    A set with a line missing or damaged raises :class:`ValueError`.
    """
    lines = Path(path).read_text(encoding="utf-8-sig", errors="replace").splitlines()
    found: list[TwoLineElements] = []
    name = first = ""
    for number, line in enumerate((text.rstrip() for text in lines), start=1):
        if first:
            try:
                found.append(TwoLineElements(first, line, name))
            except ValueError as error:
                msg = f"{path!s}: lines {number - 1} and {number}: {error}"
                raise ValueError(msg) from error
            name = first = ""
        elif line.startswith("1 "):
            first = line
        elif line.startswith("2 "):
            msg = f"{path!s}: line {number} is a line 2 with no line 1 before it"
            raise ValueError(msg)
        elif line:
            name = line.removeprefix("0 ").strip()
    if first or name or not found:
        cut = f"its last line has no elements after it: {first or name!r}"
        msg = f"{path!s}: " + (cut if first or name else "no element set in it")
        raise ValueError(msg)
    return tuple(found)


def _checked(form: re.Pattern[str], line: str) -> re.Match[str]:
    """A line of a TLE matched to its columns, with its checksum verified."""
    found = form.fullmatch(line)
    if found is None:
        msg = f"not line {form.pattern[0]} of a TLE, by its columns: {line!r}"
        raise ValueError(msg)
    total = sum(int(c) if c.isdigit() else c == "-" for c in line[:68]) % 10
    if str(total) != line[68]:
        msg = f"line {form.pattern[0]} of a TLE has checksum {line[68]}, not its {total}: {line!r}"
        raise ValueError(msg)
    return found
