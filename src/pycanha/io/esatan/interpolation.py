"""Interpolation functions of ESATAN data-block expressions, as calls of tables.

A node or conductor expression of a ``.d`` file may interpolate in an array
at a temperature: ``INTRP1(x, A, N)`` and ``NODFN1(Tn, A, N)`` interpolate
``A`` (a ``$TABLE`` of one variable, or a REAL array ``A(2, n)`` of x, y
pairs) at ``x``; ``CNDFN1(Tn1, Tn2, A, N)`` at the mean of the two
temperatures; ``INTRP2(x, y, A, N)`` interpolates a ``$TABLE`` of two
variables ``A(X, Y)``. ``N`` is the order of interpolation; outside the data
the nearest value is taken. ``CNDFN3(Tn1, Tn2, A)`` is the mean of ``A``
between the two temperatures (its integral over them divided by their
difference). The shorthands ``NODFNC(1, A, N)`` of a node entity and
``CNDFNC(1, A, N)`` / ``CNDFNC(3, A)`` of a GL read the temperatures of the
entity's node or of the conductor's two nodes.

The formula engine has tables of one variable that a formula calls as
``name(argument)``, linear and taking the end value outside the data, and
as ``name(from, to)`` for their mean between two arguments. This
module finds the interpolation calls of an expression and has each one
rewritten as such calls; :class:`~pycanha.io.esatan_reader.ESATANReader`
registers the tables. A table of two variables on a full grid becomes a sum
of products of tables of one variable: with ``g_j`` the values at the
``j``-th ``Y`` of the grid interpolated in ``X``, and ``w_j`` the linear hat
of that ``Y`` (1 there, 0 at the other ``Y``),
``f(x, y) = sum_j g_j(x) w_j(y)`` is the bilinear interpolation, the nearest
value outside the grid included.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "FUNCTIONS",
    "Call",
    "InterpolationError",
    "bilinear_grid",
    "has_calls",
    "rewrite_calls",
    "value_arguments",
]

#: The interpolation functions read, with their number of arguments.
FUNCTIONS: Final[dict[str, tuple[int, ...]]] = {
    "INTRP1": (3,),
    "NODFN1": (3,),
    "CNDFN1": (4,),
    "INTRP2": (4,),
    "CNDFN3": (3,),
    "NODFNC": (2, 3),
    "CNDFNC": (2, 3),
}

_CALL_RE = re.compile(r"\b(INTRP1|INTRP2|NODFN1|CNDFN1|CNDFN3|NODFNC|CNDFNC)\s*\(", re.IGNORECASE)


class InterpolationError(ValueError):
    """An interpolation call that cannot be made a call of tables."""


@dataclass(frozen=True)
class Call:
    """One interpolation call: the function (upper case) and its arguments, as written."""

    function: str
    arguments: tuple[str, ...]


def has_calls(expr: str) -> bool:
    """Whether ``expr`` calls an interpolation function."""
    return _CALL_RE.search(expr) is not None


def value_arguments(call: Call) -> tuple[str, ...]:
    """The arguments of ``call`` that are values of its variables (double precision ones).

    The shorthands NODFNC and CNDFNC take none: they read the node temperatures.
    """
    count = {"CNDFN1": 2, "INTRP2": 2, "CNDFN3": 2, "NODFNC": 0, "CNDFNC": 0}
    return call.arguments[: count.get(call.function, 1)]


def rewrite_calls(expr: str, rewrite: Callable[[Call], str]) -> str:
    """``expr`` with every interpolation call replaced by ``rewrite(call)``.

    The arguments of a call are rewritten first, so a call inside another
    reaches ``rewrite`` already replaced.
    """
    parts: list[str] = []
    position = 0
    while (match := _CALL_RE.search(expr, position)) is not None:
        opening = match.end() - 1
        closing = _closing(expr, opening)
        arguments = tuple(
            rewrite_calls(argument.strip(), rewrite)
            for argument in _arguments(expr[opening + 1 : closing])
        )
        function = match.group(1).upper()
        if len(arguments) not in FUNCTIONS[function]:
            allowed = " or ".join(str(count) for count in FUNCTIONS[function])
            msg = f"{function} takes {allowed} arguments, {len(arguments)} given"
            raise InterpolationError(msg)
        parts.append(expr[position : match.start()])
        parts.append(rewrite(Call(function, arguments)))
        position = closing + 1
    parts.append(expr[position:])
    return "".join(parts)


def _closing(expr: str, opening: int) -> int:
    """Index of the parenthesis that closes the one at ``opening``."""
    depth = 0
    for index in range(opening, len(expr)):
        if expr[index] == "(":
            depth += 1
        elif expr[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    msg = f"unbalanced parentheses in {expr!r}"
    raise InterpolationError(msg)


def _arguments(text: str) -> list[str]:
    """The arguments of a call: ``text`` cut at its commas outside parentheses."""
    arguments: list[str] = []
    depth = 0
    start = 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            arguments.append(text[start:index])
            start = index + 1
    arguments.append(text[start:])
    return arguments


def bilinear_grid(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The grid of a table of two variables: ``(xs, ys, values)``.

    ``values[i, j]`` is the value at ``(xs[i], ys[j])``. ``points`` has one
    row per tabulated value: x, y, value. Every x of the
    table must have a value at every y, once.
    """
    xs = np.unique(points[:, 0])
    ys = np.unique(points[:, 1])
    if len(points) != len(xs) * len(ys):
        msg = "its values are not on a full grid of its two variables"
        raise InterpolationError(msg)
    values = np.full((len(xs), len(ys)), np.nan)
    rows = np.searchsorted(xs, points[:, 0])
    columns = np.searchsorted(ys, points[:, 1])
    values[rows, columns] = points[:, 2]
    if np.isnan(values).any():
        msg = "its values are not on a full grid of its two variables"
        raise InterpolationError(msg)
    return xs, ys, values
