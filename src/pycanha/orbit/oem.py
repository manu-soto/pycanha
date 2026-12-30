"""Orbits from a CCSDS Orbit Ephemeris Message (OEM), the file operators exchange.

The text form of the message (keyword = value, CCSDS 502.0-B) is read: per
segment, a block of metadata and rows of date, position [km] and velocity
[km/s]. Accelerations and covariances are not used, nor is the interpolation
the metadata recommend: :class:`~pycanha.orbit.Ephemeris` interpolates with the
velocities.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ._dates import TIME_SYSTEMS, Instant
from ._frames import to_j2000
from .bodies import Planet
from .orbits import Ephemeris

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import NDArray

__all__ = ["read_oem"]

#: Frames whose axes are those of J2000: ICRF's are within 0.03 arcseconds of them.
_J2000_AXES = re.compile(r"EME2000|J2000|GCRF\d?|ICRF\d?")
_OF_DATE = {
    "TOD": "TOD",
    "TOD_EARTH": "TOD",
    "MOD": "MOD",
    "MOD_EARTH": "MOD",
    "TEME": "TEME",
    "TEMEOFDATE": "TEME",
}


@dataclass
class _Segment:
    """The metadata of a segment and its rows, each with its line number."""

    line: int
    metadata: dict[str, str] = field(default_factory=dict)
    rows: list[tuple[int, list[str]]] = field(default_factory=list)

    def value(self, keyword: str) -> str:
        if keyword not in self.metadata:
            msg = f"the metadata of line {self.line} have no {keyword}"
            raise ValueError(msg)
        return self.metadata[keyword]

    def date(self, *keywords: str) -> Instant:
        """The date in the first of ``keywords`` that is given."""
        keyword = next((k for k in keywords if k in self.metadata), keywords[-1])
        system = self.value("TIME_SYSTEM").upper()
        if system not in TIME_SYSTEMS:
            msg = f"TIME_SYSTEM {system} is not read, only {', '.join(TIME_SYSTEMS)}"
            raise ValueError(msg)
        try:
            return Instant.from_text(self.value(keyword), system)
        except ValueError as error:
            msg = f"{keyword} of the metadata of line {self.line}: {error}"
            raise ValueError(msg) from None


def read_oem(path: str | Path, *, epoch: str | None = None) -> tuple[Ephemeris, ...]:
    """The orbit in an OEM file, one :class:`Ephemeris` per segment of the file.

    A segment ends where the path stops being smooth, as at a manoeuvre, so
    nothing is interpolated from one to the next. All of them share one clock,
    whose time 0 is the UTC date ``epoch``, or the start of the first segment.
    Rows outside the useable span that a segment states, which are there for
    interpolation alone, are left out.

    The file must be about the Earth. Its frame may be EME2000, ICRF or GCRF,
    whose axes agree within 0.03 arcseconds, or one of a date (TOD, MOD, TEME),
    which is turned to them; its dates, in UTC, TAI, GPS, TT or TDB. Any other
    raises :class:`ValueError`. So does a damaged file: with a row that does not
    follow from the one before it under the Earth's gravity, because it is wrong
    or many are missing between them, or with more than one missing at an end.
    Rows more than some 50 degrees of orbit apart are refused for the same reason.
    """
    try:
        text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
        segments = _segments(text.splitlines())
        zero = (
            segments[0].date("USEABLE_START_TIME", "START_TIME")
            if epoch is None
            else Instant.from_text(epoch)
        )
        return tuple(_ephemeris(segment, zero) for segment in segments)
    except ValueError as error:
        msg = f"{path!s}: {error}"
        raise ValueError(msg) from error


def _segments(lines: Iterable[str]) -> list[_Segment]:
    """The segments of a file, with their values as text."""
    segments: list[_Segment] = []
    block = ""
    for number, line in enumerate(lines, start=1):
        words = line.split()
        if not words or words[0] == "COMMENT":
            continue
        keyword, equals, value = (part.strip() for part in line.partition("="))
        if not block:
            if keyword != "CCSDS_OEM_VERS":
                msg = f"not an OEM in text form, which starts with CCSDS_OEM_VERS: {line[:60]!r}"
                raise ValueError(msg)
            block = "header"
        elif keyword == "META_START":
            segments.append(_Segment(line=number))
            block = "metadata"
        elif keyword == "META_STOP" and block == "metadata":
            block = "rows"
        elif segments and keyword in ("COVARIANCE_START", "COVARIANCE_STOP"):
            block = "covariance" if keyword.endswith("START") else "rows"
        elif block == "rows":
            segments[-1].rows.append((number, words))
        elif block != "covariance":
            if not equals:
                msg = f"line {number} is no keyword = value of the {block}: {line[:60]!r}"
                raise ValueError(msg)
            if segments:
                segments[-1].metadata[keyword] = value
    if not segments:
        msg = "the file has no META_START"
        raise ValueError(msg)
    return segments


def _ephemeris(segment: _Segment, zero: Instant) -> Ephemeris:
    centre = segment.value("CENTER_NAME")
    if centre.upper() != "EARTH":
        msg = f"CENTER_NAME {centre} is not read, only EARTH"
        raise ValueError(msg)
    frame = segment.value("REF_FRAME").upper()
    if frame not in _OF_DATE and not _J2000_AXES.fullmatch(frame):
        msg = f"REF_FRAME {frame} is not read, only EME2000, ICRF, GCRF, TOD, MOD and TEME"
        raise ValueError(msg)
    system = segment.value("TIME_SYSTEM").upper()
    start = segment.date("USEABLE_START_TIME", "START_TIME").seconds_since(zero)
    stop = segment.date("USEABLE_STOP_TIME", "STOP_TIME").seconds_since(zero)

    if len(segment.rows) < 2:
        msg = f"the segment of line {segment.line} has {len(segment.rows)} rows, and needs two"
        raise ValueError(msg)
    dates, states = _rows(segment, system)
    time = np.array([date.seconds_since(zero) for date in dates])
    states *= 1.0e3
    _check_path(time, states, [number for number, _ in segment.rows])
    if frame in _OF_DATE:
        when = [segment.date("REF_FRAME_EPOCH")] if "REF_FRAME_EPOCH" in segment.metadata else dates
        turn = to_j2000(_OF_DATE[frame], np.array([date.centuries for date in when]))
        states = np.einsum("nij,nkj->nki", turn, states.reshape(-1, 2, 3)).reshape(-1, 6)
    read = Ephemeris(time=time, position=states[:, :3], velocity=states[:, 3:])
    return _within(read, start, stop, segment.line, zero.utc_text())


def _rows(segment: _Segment, system: str) -> tuple[list[Instant], NDArray[np.float64]]:
    """The dates of the rows and their states ``(n, 6)``, in the units of the file."""
    dates: list[Instant] = []
    states = np.empty((len(segment.rows), 6))
    for k, (number, words) in enumerate(segment.rows):
        problem = ""
        if len(words) not in (7, 10):
            problem = f"a row is a date and 6 or 9 numbers, got {len(words)} values"
        else:
            try:
                dates.append(Instant.from_text(words[0], system))
                states[k] = [float(word) for word in words[1:7]]
            except ValueError as error:
                problem = str(error)
        if not problem and k and not dates[k - 1] < dates[k]:
            problem = "its date is not after that of the row before"
        if problem:
            msg = f"line {number}: {problem}"
            raise ValueError(msg)
    return dates, states


def _check_path(time: NDArray[np.float64], states: NDArray[np.float64], lines: list[int]) -> None:
    """Refuse rows that are not consecutive states of one orbit about the Earth.

    The path from a row to the next is integrated from the velocities at both and
    from gravity there. Integral and rows part by less than a thousandth of the
    distance to the Earth's centre while the rows are less than 50 degrees of
    orbit apart, where the interpolation between them is as good as 0.1 degrees.
    """
    position, velocity = states[:, :3], states[:, 3:]
    distance = np.linalg.norm(position, axis=1)
    gravity = -Planet.earth().mu * position / distance[:, None] ** 3
    step = np.diff(time)[:, None]
    travelled = step / 2 * (velocity[:-1] + velocity[1:]) - step**2 / 12 * np.diff(gravity, axis=0)
    off = np.linalg.norm(np.diff(position, axis=0) - travelled, axis=1)
    follows = off <= 1e-3 * distance[1:]
    if not follows.all():
        k = int(np.argmin(follows))
        msg = (
            f"line {lines[k + 1]}: its state is not that of line {lines[k]} {step[k, 0]:g} s "
            f"later, by {off[k] / 1e3:.3g} km: rows are missing, or too far apart, or one is wrong"
        )
        raise ValueError(msg)


def _within(read: Ephemeris, start: float, stop: float, line: int, epoch: str) -> Ephemeris:
    """The ephemeris from ``start`` to ``stop``, its span by the metadata of ``line``."""
    time = read.time
    if time[0] - start > time[1] - time[0] or stop - time[-1] > time[-1] - time[-2]:
        msg = (
            f"the rows of the segment of line {line} run from {time[0]:g} to {time[-1]:g} s and "
            f"its metadata from {start:g} to {stop:g} s: rows are missing"
        )
        raise ValueError(msg)
    start, stop = max(start, time[0]), min(stop, time[-1])
    if not start < stop:
        msg = f"the useable span of the segment of line {line} is empty"
        raise ValueError(msg)
    inside = time[(time > start) & (time < stop)]
    kept = np.concatenate([[start], inside, [stop]])
    position, velocity = read.interpolate(kept)
    return Ephemeris(time=kept, position=position, velocity=velocity, epoch=epoch)
