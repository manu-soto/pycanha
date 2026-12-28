"""Temperature unit designators of an ESATAN analysis file.

A literal may carry a unit designator -- ``[C]``, ``[K]``, ``[F]`` or ``[R]``
-- and the ``$MODEL`` line may name the unit of the literal temperatures of
``$NODES`` (``TEMP = K``).  ESATAN-TMS converts such literals to degrees
Celsius when it reads the file, and so does :func:`convert_designators`, so
the rest of the reader sees plain numbers.  A sign before the literal is part
of it: ``-40.0[F]`` is -40 degrees Celsius.
"""

from __future__ import annotations

import re
from typing import Final

from .control import TABS
from .preprocessor import map_outside_strings

__all__ = ["UNITS", "convert_designators", "has_designators", "to_celsius"]

#: The temperature units a designator or ``TEMP =`` may name.
UNITS: Final[frozenset[str]] = frozenset({"C", "K", "F", "R"})

_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
# A literal with its designator, and the sign before it when that sign belongs
# to the literal (it follows '=', ',', '(' or the start of the text).
_LITERAL_RE = re.compile(
    r"(?P<lead>^|[=,(])(?P<space>\s*)(?P<sign>[+-]?)\s*(?P<num>" + _NUMBER + r")"
    r"\s*\[\s*(?P<unit>[A-Za-z])\s*\]"
    r"|(?<![A-Za-z0-9_.])(?P<bare>" + _NUMBER + r")\s*\[\s*(?P<bare_unit>[A-Za-z])\s*\]",
    re.MULTILINE,
)
# An array definition with designators for its x and y values:
# ``NAME(2, n)[K, .] /SIZE = m/ = x1, y1, x2, y2, ...;``
_ARRAY_RE = re.compile(
    r"(?P<head>\b(?P<name>[A-Za-z_]\w*)\s*\(\s*(?P<dim1>\d+)\s*(?:,\s*\d+\s*)*\))"
    r"\s*\[\s*(?P<x>[A-Za-z.])\s*,\s*(?P<y>[A-Za-z.])\s*\]"
    r"(?P<size>\s*/[^/;]*/)?\s*=\s*(?P<values>[^;]*);",
)
_REPEAT_RE = re.compile(r"^\s*(\d+)\s*@\s*(.+?)\s*$")
_DESIGNATOR_RE = re.compile(r"\[\s*(?:[A-Za-z.]\s*,\s*[A-Za-z.]|[A-Za-z])\s*\]")


def to_celsius(value: float, unit: str) -> float:
    """``value`` in ``unit`` (C, K, F or R), in degrees Celsius; ValueError otherwise."""
    unit = unit.upper()
    if unit == "C":
        return value
    if unit == "K":
        return value - TABS
    if unit == "F":
        return (value - 32.0) * 5.0 / 9.0
    if unit == "R":
        return value * 5.0 / 9.0 - TABS
    msg = f"unknown temperature unit [{unit}]; expected one of C, K, F, R"
    raise ValueError(msg)


def has_designators(text: str) -> bool:
    """Whether ``text`` holds a unit designator outside its character strings."""
    if "[" not in text:
        return False
    found = False

    def search(stretch: str) -> str:
        nonlocal found
        found = found or _DESIGNATOR_RE.search(stretch) is not None
        return stretch

    map_outside_strings(text, search)
    return found


def convert_designators(
    text: str,
    errors: list[str] | None = None,
    temperature_axes: dict[str, tuple[bool, bool]] | None = None,
    *,
    shift: float = 0.0,
) -> str:
    """Replace every designated literal of a data block by its value in degC plus ``shift``.

    ``72.5[K]`` becomes ``(-200.65)``; an array defined with ``[x, y]``
    designators gets its x and y values converted and the designators
    removed, and ``temperature_axes`` is told which of its two values are
    temperatures.  Character strings are left alone.  A designator this
    function cannot convert is left as written and described in ``errors``.
    """
    if "[" not in text:
        return text
    problems: list[str] = [] if errors is None else errors
    axes: dict[str, tuple[bool, bool]] = {} if temperature_axes is None else temperature_axes

    def literal(match: re.Match[str]) -> str:
        bare = match.group("bare")
        try:
            if bare is not None:
                return _operand(to_celsius(_number(bare), match.group("bare_unit")) + shift)
            value = _number(match.group("num"))
            if match.group("sign") == "-":
                value = -value
            converted = to_celsius(value, match.group("unit")) + shift
        except ValueError as exc:
            problems.append(f"{match.group(0).strip()}: {exc}")
            return match.group(0)
        return match.group("lead") + match.group("space") + _operand(converted)

    def array(match: re.Match[str]) -> str:
        units = (match.group("x").upper(), match.group("y").upper())
        if int(match.group("dim1")) != 2:
            problems.append(
                f"{match.group('head')}: unit designators [{units[0]}, {units[1]}] apply to "
                "x, y pairs, so the first dimension must be 2"
            )
            return match.group(0)
        values: list[str] = []
        for raw in match.group("values").split(","):
            token = raw.strip()
            if not token:
                continue
            repeat = _REPEAT_RE.match(token)
            values.extend([repeat.group(2)] * int(repeat.group(1)) if repeat else [token])
        try:
            converted = [
                token
                if units[i % 2] == "."
                else repr(to_celsius(_number(token), units[i % 2]) + shift)
                for i, token in enumerate(values)
            ]
        except ValueError as exc:
            problems.append(f"{match.group('head')}: {exc}")
            return match.group(0)
        axes[match.group("name")] = (units[0] != ".", units[1] != ".")
        size = match.group("size") or ""
        return f"{match.group('head')}{size} = {', '.join(converted)};"

    return map_outside_strings(
        text, lambda stretch: _LITERAL_RE.sub(literal, _ARRAY_RE.sub(array, stretch))
    )


def _number(text: str) -> float:
    return float(re.sub(r"[Dd]", "e", text))


def _operand(value: float) -> str:
    # In parentheses: a negative value must stay one operand (2.0 * -200.65).
    return f"({value!r})" if value < 0 else repr(value)
