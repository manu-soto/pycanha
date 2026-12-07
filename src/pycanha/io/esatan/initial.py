"""Straight-line ``$INITIAL`` blocks of an ESATAN analysis file.

``$INITIAL`` runs once, before the solution.  When it holds only assignments
and status changes -- no control flow, no other call -- its effect on the
model is fixed and can be applied when the file is read.  This module splits
such a block into statements; the reader evaluates them with
:mod:`pycanha.io.esatan.fortran`, in single precision for a real literal
without a ``D`` exponent, as the solution program compiles them.

Anything else -- a label, an ``IF``, a ``DO``, a call other than ``GENMOR``,
``VFAC`` or ``STATST('Nn', 'B' | 'D')`` -- raises
:class:`InitialNotSupportedError`, and the caller applies nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .preprocessor import comment_start, is_fortran_comment_line

__all__ = [
    "Assignment",
    "Conductor",
    "InitialNotSupportedError",
    "StatusChange",
    "conductor",
    "parse_statement",
    "statements",
]

_ASSIGNMENT_RE = re.compile(
    r"^(?P<target>[A-Za-z_]\w*(?:\s*\(\s*\d+\s*,\s*\d+\s*(?:,\s*\d+\s*)?\))?)"
    r"\s*=(?!=)\s*(?P<expr>.+)$"
)
_CONDUCTOR_RE = re.compile(r"^(GL|GR)\((\d+),(\d+)(?:,(\d+))?\)$")
_STATST_RE = re.compile(r"^CALL\s+STATST\s*\(\s*'N(\d+)'\s*,\s*'([BD])'\s*\)$", re.IGNORECASE)
# GENMOR and VFAC: work the reader does when it reads the data blocks.
_GENMOR_RE = re.compile(r"^(?:CALL\s+)?(?:GENMOR|VFAC)(?:\s*\(\s*\))?$", re.IGNORECASE)
_FIXED_FORM_LABEL: Final[int] = 5


class InitialNotSupportedError(ValueError):
    """A statement this module does not apply; the block is then left alone."""


@dataclass(frozen=True)
class Assignment:
    """``target = expr``: a node entity, a conductor or a constant."""

    target: str
    expr: str


@dataclass(frozen=True)
class StatusChange:
    """``CALL STATST('Nn', 'B' | 'D')``: node ``node`` made boundary or diffusive."""

    node: int
    boundary: bool


@dataclass(frozen=True)
class Conductor:
    """``GL(1, 2)`` or ``GL(1, 2, 2)``: a conductor of a pair, the first by default."""

    kind: str
    node1: int
    node2: int
    sequence: int = 1


def statements(text: str) -> list[str]:
    """The statements of an operations block in fixed form, comments removed.

    Columns 1-5 hold a label, column 6 a continuation mark, the statement
    starts in column 7; a tab stands for eight spaces.  A label raises
    :class:`InitialNotSupportedError` (it can only be a jump target).
    ``GENMOR``, where ESATAN-TMS's preprocessor puts the code that evaluates
    the expressions of the data blocks, is left out: the reader's formulas do
    that work.  So is ``VFAC``, which the reader applies to the view factors
    when it reads them.
    """
    out: list[str] = []
    for raw in text.expandtabs(8).splitlines():
        if is_fortran_comment_line(raw):
            continue
        cut = comment_start(raw)
        line = (raw if cut == -1 else raw[:cut]).rstrip()
        if not line.strip():
            continue
        label = line[:_FIXED_FORM_LABEL]
        mark = line[_FIXED_FORM_LABEL : _FIXED_FORM_LABEL + 1]
        body = line[_FIXED_FORM_LABEL + 1 :].strip()
        if label.strip():
            msg = f"{line.strip()!r} has text in columns 1-5 (a label or not in fixed form)"
            raise InitialNotSupportedError(msg)
        if mark not in ("", " ", "0") and out:
            out[-1] += " " + body
        else:
            out.append(body)
    return [statement for statement in out if not _GENMOR_RE.match(statement)]


def parse_statement(statement: str) -> Assignment | StatusChange:
    """An assignment or a status change; anything else raises."""
    status = _STATST_RE.match(statement)
    if status is not None:
        return StatusChange(int(status.group(1)), status.group(2).upper() == "B")
    # An IF, a DO or a CALL never matches: no '=' follows their first word.
    assignment = _ASSIGNMENT_RE.match(statement)
    if assignment is None:
        msg = f"{statement!r} is not an assignment"
        raise InitialNotSupportedError(msg)
    target = re.sub(r"\s+", "", assignment.group("target"))
    return Assignment(target, assignment.group("expr").strip())


def conductor(target: str) -> Conductor | None:
    """The conductor ``target`` names (``GL(1,2)``, ``GR(3,4,2)``), or ``None``."""
    match = _CONDUCTOR_RE.match(target)
    if match is None:
        return None
    sequence = int(match.group(4)) if match.group(4) else 1
    return Conductor(match.group(1), int(match.group(2)), int(match.group(3)), sequence)
