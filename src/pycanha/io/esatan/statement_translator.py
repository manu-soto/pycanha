"""Best-effort translation of ESATAN imperative blocks to Python.

The blocks ``$INITIAL`` / ``$EXECUTION`` / ``$VARIABLES1`` / ``$VARIABLES2`` /
``$SUBROUTINES`` contain Mortran/Fortran-flavoured imperative code.  This
module translates each *logical line* to a line of Python, on a best-effort
basis:

* node-attribute assignments  -> ``model.nodes.set_<attr>(num, <rhs>)``
* other assignments           -> ``<name> = <rhs>`` (plain Python local)
* ``CALL <name>(...)``         -> ``# CALL <name>(...)`` (commented verbatim)
* Fortran ``C``/``*`` comments -> ``# <text>``
* anything else (DO/IF/SUBROUTINE/...) -> ``# UNTRANSLATED: <line>``

A statement is told by how it starts, so one regular expression per form reads
it, whatever its length; the right-hand side is copied, not parsed.  Reading
one logical line at a time keeps v1 simple and robust; multi-line control flow
(DO/IF/SUBROUTINE) is a later milestone that will move to a whole-block
grammar.  To run a block rather than sketch it, see
:mod:`pycanha.io.esatan.ops`.

The model is never executed or mutated here — the output is a text template
the analyst can copy in whole or in part.
"""

from __future__ import annotations

import re

from .attributes import ESATAN_NODE_ATTRS
from .preprocessor import comment_start, is_fortran_comment_line, sanitise_d_notation

# Fortran's fixed form: columns 1 to 5 hold a label, column 6 marks a
# continuation line, and a tab counts as eight blanks (as in .ops.source).
_LABEL_COLUMNS = 5
_TAB = " " * 8

# LHS of an entity assignment: an attribute prefix immediately followed by a
# node number, e.g. ``QI1060``, ``T2000``, ``C27``.
_ENTITY_LHS_RE = re.compile(r"^([A-Za-z]+)(\d+)$")
# A string, or a node temperature read in an expression.
_STRING_OR_TEMPERATURE_RE = re.compile(
    r"""'[^']*'|"[^"]*"|(?<![A-Za-z0-9_.:])(T\d+)\b""", re.IGNORECASE
)
# The word CALL, whatever follows it: ``CALL = 5`` is taken for a call too.
_CALL_RE = re.compile(r"CALL\b", re.IGNORECASE)
# ``NAME = <anything>``. A name holds ASCII letters only, and only blanks and
# tabs may come before the ``=``.
_ASSIGNMENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)[ \t]*=(.+)")


def translate_block(block_name: str, text: str, *, tabs: float = 0.0) -> list[str]:
    """Translate one imperative block body to a list of Python source lines.

    ``tabs`` is added to the temperatures the block sets, and taken from the
    ones it reads (``T5`` on a right side): the model holds them in kelvin,
    the file less its TABS.
    """
    _ = block_name  # reserved for future block-specific handling (M2/M3)
    return [_translate_logical_line(line, tabs) for line in _logical_lines(text)]


def count_statements(text: str) -> int:
    """Number of statements in an operations block (comments and blank lines aside)."""
    return len(code_lines(text))


def code_lines(text: str) -> list[str]:
    """The code of each logical line of an operations block, without its comment.

    Comment lines and blank lines are left out; continuation lines are joined.
    """
    out: list[str] = []
    for line in _logical_lines(text):
        if is_fortran_comment_line(line):
            continue
        stripped = line.strip()
        cut = comment_start(stripped)
        code = (stripped if cut == -1 else stripped[:cut]).strip()
        if code:
            out.append(code)
    return out


def _logical_lines(text: str) -> list[str]:
    """Split ``text`` into logical lines, joining the continuations.

    A line goes on with the one before when that one ends in ``&``, or when it
    has a mark in column 6 and nothing before it, as Fortran's fixed form
    writes it.  After a line that ends in ``&`` only another ``&`` is a mark:
    the line may start in any column.  Physical lines are preserved verbatim
    (no stripping) so the
    Fortran column-1 comment marker can be detected by
    :func:`_translate_logical_line`.
    """
    out: list[str] = []
    parts: list[str] = []
    for physical in text.splitlines():
        more = _continued_text(physical)
        if parts and not physical.lstrip().startswith("&"):
            more = None
        if more is not None and (parts or (out and _code(out[-1]))):
            # What follows column 6 joins what is written so far as it is:
            # ``TABS = 2`` and ``&73.15`` make 273.15.
            head = _join_parts(parts) if parts else out.pop()
            parts = []
            physical = _code(head) + more  # noqa: PLW2901 -- the line read so far
        stripped = physical.rstrip()
        if stripped.endswith("&"):
            parts.append(stripped[:-1])
            continue
        parts.append(physical)
        out.append(_join_parts(parts))
        parts = []
    if parts:
        out.append(_join_parts(parts))
    return out


def _continued_text(physical: str) -> str | None:
    """What a line marked in column 6 adds to the one before; None for any other line."""
    line = physical.replace("\t", _TAB).rstrip()
    if line[:_LABEL_COLUMNS].strip() or line[_LABEL_COLUMNS : _LABEL_COLUMNS + 1] in ("", *" 0#"):
        return None
    return line[_LABEL_COLUMNS + 1 :]


def _code(line: str) -> str:
    """A line without its comment, its indentation kept; empty for a comment line."""
    if is_fortran_comment_line(line):
        return ""
    cut = comment_start(line)
    return (line if cut == -1 else line[:cut]).rstrip()


def _join_parts(parts: list[str]) -> str:
    """Join continuation pieces; the first keeps its leading indentation."""
    if len(parts) == 1:
        return parts[0]
    head = parts[0].rstrip()
    tail = " ".join(piece.strip() for piece in parts[1:] if piece.strip())
    return f"{head} {tail}" if tail else head


def _translate_logical_line(line: str, tabs: float) -> str:
    if is_fortran_comment_line(line):
        return _comment(line[1:])
    stripped = line.strip()
    if not stripped:
        return ""
    if stripped.startswith("#"):
        return _comment(stripped[1:])
    cut = comment_start(stripped)  # drop inline ESATAN comment; a '#' in a string stays
    code = (stripped if cut == -1 else stripped[:cut]).strip()
    if not code:
        return ""
    return _translate_statement(code, tabs)


def _translate_statement(code: str, tabs: float) -> str:
    if _CALL_RE.match(code):
        # Recognised, but intentionally not executed: comment it verbatim.
        return f"# {code}"
    assignment = _ASSIGNMENT_RE.fullmatch(code)
    if assignment is None:
        return f"# UNTRANSLATED: {code}"
    return _translate_assignment(assignment.group(1), assignment.group(2), tabs)


def _translate_assignment(name: str, value: str, tabs: float) -> str:
    rhs = sanitise_d_notation(value.strip())
    if tabs:
        rhs = _STRING_OR_TEMPERATURE_RE.sub(
            lambda read: f"({read.group(1)} - {tabs!r})" if read.group(1) else read.group(0), rhs
        )

    match = _ENTITY_LHS_RE.match(name)
    if match:
        python_attr = ESATAN_NODE_ATTRS.get(match.group(1).upper())
        if python_attr is not None:
            node_num = int(match.group(2))
            if python_attr == "T" and tabs:
                rhs = f"{rhs} + {tabs!r}"
            # Setter is uniformly "set_" + python attribute (set_T, set_qi, ...).
            return f"model.nodes.set_{python_attr}({node_num}, {rhs})"
    return f"{name} = {rhs}"


def _comment(text: str) -> str:
    text = text.strip()
    return f"# {text}" if text else "#"
