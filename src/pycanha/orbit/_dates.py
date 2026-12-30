"""Dates of orbit files: an instant from its text in one of several time scales.

A clock of seconds needs a scale without jumps, so an :class:`Instant` is kept
in TAI. The scales differ from it by a constant, except UTC, which falls one
second further behind at each leap second.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date

__all__ = ["CENTURY", "TIME_SYSTEMS", "Instant"]

_DAY_S = 86400
#: Day number (:meth:`datetime.date.toordinal`) and TAI second of the J2000 epoch,
#: 2000-01-01T12:00:00 TT.
_J2000_DAY = date(2000, 1, 1).toordinal()
_J2000_SECOND = 43200.0 - 32.184
#: A Julian century [s].
CENTURY = 36525.0 * _DAY_S

#: First day of each value of TAI - UTC, from 10 s in 1972 up, one second more each time
#: (IERS Bulletin C; number 72, of July 2026, adds none before July 2027).
_LEAPS = [
    date(year, month, 1).toordinal()
    for year, month in (
        *((1972, 1), (1972, 7), (1973, 1), (1974, 1), (1975, 1), (1976, 1), (1977, 1)),
        *((1978, 1), (1979, 1), (1980, 1), (1981, 7), (1982, 7), (1983, 7), (1985, 7)),
        *((1988, 1), (1990, 1), (1991, 1), (1992, 7), (1993, 7), (1994, 7), (1996, 1)),
        *((1997, 7), (1999, 1), (2006, 1), (2009, 1), (2012, 7), (2015, 7), (2017, 1)),
    )
]
#: TAI less each scale of constant difference [s]. TDB stays within 2 ms of TT.
_TAI_LESS = {"TAI": 0.0, "GPS": 19.0, "TT": -32.184, "TDB": -32.184}
#: The scales a date may be in.
TIME_SYSTEMS = ("UTC", *_TAI_LESS)

_TEXT = re.compile(
    r"(\d{4})-(?:(\d{2})-(\d{2})|(\d{3}))T(\d{2}):(\d{2}):(\d{2}(?:\.\d*)?)Z?", re.ASCII
)


def _tai_less_utc(day: int) -> int:
    """TAI - UTC [s] on a UTC day."""
    if day < _LEAPS[0]:
        msg = f"UTC is read from 1972 on, not on {date.fromordinal(day)}"
        raise ValueError(msg)
    return 9 + bisect_right(_LEAPS, day)


@dataclass(frozen=True, order=True)
class Instant:
    """An instant: the TAI day (:meth:`datetime.date.toordinal`) and the seconds into it."""

    day: int
    second: float

    @classmethod
    def at(cls, day: int, second: float, time_system: str = "UTC") -> Instant:
        """``second`` seconds into a day of one of :data:`TIME_SYSTEMS`."""
        ahead = _tai_less_utc(day) if time_system == "UTC" else _TAI_LESS[time_system]
        # To the nanosecond, so that round-off never leaves a midnight on the day before.
        days, second = divmod(round(second + ahead, 9), _DAY_S)
        return cls(day + int(days), second)

    @classmethod
    def from_text(cls, text: str, time_system: str = "UTC") -> Instant:
        """From ``YYYY-MM-DDThh:mm:ss``, or ``YYYY-DDDThh:mm:ss`` with the day of the year.

        The seconds may have decimals and a ``Z`` may close the text (CCSDS 502.0-B).
        """
        found = _TEXT.fullmatch(text) if isinstance(text, str) else None
        if found is None:
            msg = f"a date is text such as 2026-12-28T12:00:00, got {text!r}"
            raise ValueError(msg)
        year, month, day, day_of_year, hour, minute = (int(x or 0) for x in found.groups()[:-1])
        second = float(found[7])
        try:
            first = date(year, 1, 1) if day_of_year else date(year, month, day)
            number = first.toordinal() + max(day_of_year - 1, 0)
            exists = date.fromordinal(number).year == year and hour < 24 and minute < 60
        except ValueError:
            number, exists = 0, False
        if not exists:
            msg = f"there is no date {text}"
            raise ValueError(msg)
        into = hour * 3600 + minute * 60 + second
        leap = time_system == "UTC" and number + 1 in _LEAPS[1:] and into >= _DAY_S
        if second >= (61.0 if leap else 60.0):
            msg = f"there is no date {text} in {time_system}"
            raise ValueError(msg)
        return cls.at(number, into, time_system)

    def utc_text(self) -> str:
        """The UTC date as :meth:`from_text` reads it, to the nanosecond."""
        day, second = self.day, self.second
        if second < _tai_less_utc(day):
            day, second = day - 1, second + _DAY_S
        nanoseconds = round((second - _tai_less_utc(day)) * 1e9)
        whole, decimals = divmod(nanoseconds, 10**9)
        # The second a leap adds is the 60 of the day's last minute.
        minutes = min(whole // 60, 1439)
        tail = f".{decimals:09d}".rstrip("0") if decimals else ""
        hour, minute = divmod(minutes, 60)
        clock = f"{hour:02d}:{minute:02d}:{whole - minutes * 60:02d}{tail}"
        return f"{date.fromordinal(day)}T{clock}Z"

    def seconds_since(self, other: Instant) -> float:
        """Seconds elapsed from ``other``, to the nanosecond."""
        return round((self.day - other.day) * _DAY_S + (self.second - other.second), 9)

    @property
    def centuries(self) -> float:
        """Julian centuries of TT since J2000."""
        return ((self.day - _J2000_DAY) * _DAY_S + (self.second - _J2000_SECOND)) / CENTURY
