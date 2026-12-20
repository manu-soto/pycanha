"""Pre-processing of ESATAN .d files.

Responsibilities (deliberately kept separate from block parsing):
  * read a file from disk
  * expand ``$INCLUDE "path"`` directives recursively, with cycle detection
  * sanitise Fortran D-notation (``9.76D-06`` -> ``9.76e-06``) on numeric
    literals only
  * strip ESATAN ``#`` comments and Fortran column-1 ``C`` lines from blocks
    that contain ESATAN/Mortran data syntax (LOCALS, CONSTANTS, ARRAYS,
    NODES, CONDUCTORS).  Operations blocks are kept verbatim.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from ... import log
from .errors import EsatanParseError
from .includes import IncludeResolver

if TYPE_CHECKING:
    from collections.abc import Callable

_INCLUDE_RE = re.compile(r"""\$INCLUDE\s+["']([^"']+)["']""")
# ``C = ...`` in column 1 of a data block: an assignment, not a comment (but
# ``C =====`` is a separator line).
_C_ASSIGNMENT_RE = re.compile(r"[Cc]\s*=(?!=)")
# The column-1 characters that may open a comment line in a data block ('*' is
# data there: a product continued from the line before).
_COLUMN_ONE_COMMENT = frozenset("Cc!")
# The line breaks of str.splitlines other than '\n'.
_OTHER_LINE_BREAKS = tuple(
    chr(code) for code in (0x0D, 0x0B, 0x0C, 0x1C, 0x1D, 0x1E, 0x85, 0x2028, 0x2029)
)

# Match a Fortran double-precision literal:
#   - digits with optional decimal point and decimal digits
#   - mandatory D/d exponent, optional sign, exponent digits
# The leading look-behind rejects matches that start in the middle of an
# identifier (so ``DAMPT`` and node label ``D1`` are left alone).
_FORTRAN_D_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(\d+(?:\.\d*)?|\.\d+)"
    r"[Dd]([+-]?\d+)"
)
# What every such literal holds: a quick test before the full rewrite.
_D_EXPONENT_HINT_RE = re.compile(r"[\d.][Dd][+-]?\d")


def esatan_float(text: str) -> float:
    """Parse a single ESATAN/Fortran numeric literal into a Python float.

    Accepts plain ``1.0``, exponent-style ``1.0e+00``, and Fortran
    double-precision ``1.0D+00`` / ``9.76D-06`` / ``5D0``.
    """
    raw = text.strip()
    if not raw:
        msg = "empty numeric literal"
        raise ValueError(msg)
    sanitised = _FORTRAN_D_NUMBER_RE.sub(r"\1e\2", raw)
    return float(sanitised)


def sanitise_d_notation(text: str) -> str:
    """Return ``text`` with Fortran D/d exponents rewritten to ``e``.

    Identifiers (``D1``, ``DAMPT``, ``DTIMEI``) are preserved because the
    regex requires the literal to start with a digit or decimal point.
    """
    if ("D" not in text and "d" not in text) or _D_EXPONENT_HINT_RE.search(text) is None:
        return text
    return _FORTRAN_D_NUMBER_RE.sub(r"\1e\2", text)


#: A character string of a data block: '...' (a doubled quote inside) or "...".
STRING_RE = re.compile(r"'(?:[^']|'')*'|\"[^\"]*\"")
# A line up to its first '#' outside a string; a string left open runs to the end.
_UP_TO_COMMENT_RE = re.compile(r"""(?:[^'"#]+|'[^']*(?:'|$)|"[^"]*(?:"|$))*""")


def map_outside_strings(text: str, rewrite: Callable[[str], str]) -> str:
    """``text`` with ``rewrite`` applied to every stretch outside its character strings."""
    parts = re.split(f"({STRING_RE.pattern})", text)
    return "".join(rewrite(part) if i % 2 == 0 else part for i, part in enumerate(parts))


def comment_start(line: str) -> int:
    """Index of the ``#`` that starts an ESATAN comment on ``line``, or -1.

    A ``#`` inside a character string is data, not a comment: node labels
    (``'PLATE#1'``), node lists (``'#1-100'``) and ``$INCLUDE`` paths.
    """
    match = _UP_TO_COMMENT_RE.match(line)
    end = match.end() if match is not None else 0
    return end if end < len(line) and line[end] == "#" else -1


def is_fortran_comment_line(line: str) -> bool:
    """A Fortran column-1 comment: C / c / * / ! then whitespace or end of line.

    ``C`` alone, ``C this is a comment`` and ``* foo`` are comments;
    ``Cp(2,2)``, ``CALL`` and ``CONSTANTS`` are not.
    """
    if line[:1] not in ("C", "c", "*", "!"):
        return False
    tail = line[1:2]
    return tail == "" or tail.isspace()


def strip_data_comments(text: str, skipped: list[str] | None = None) -> str:
    """Strip ESATAN ``#`` end-of-line comments and Fortran column-1 comment lines.

    Use this only on data blocks (LOCALS, CONSTANTS, ARRAYS, NODES,
    CONDUCTORS).  Operations blocks must keep their text verbatim.

    In a data block only ``#`` starts a comment in ESATAN-TMS.  A line with
    ``C``, ``c`` or ``!`` and a blank in column 1, which cannot be data, is
    skipped all the same, and appended to ``skipped`` for the caller to
    report.  ``C = 1.0`` (the capacitance of a node, or a constant named C)
    and a line that starts with ``*`` (a product continued from the line
    before) are data.
    """
    if (
        "#" not in text
        and text[:1] not in _COLUMN_ONE_COMMENT
        and not any(f"\n{first}" in text for first in _COLUMN_ONE_COMMENT)
        and not any(separator in text for separator in _OTHER_LINE_BREAKS)
    ):
        # Nothing to strip: the lines as the loop below joins them.
        return "\n".join(text.splitlines())
    lines: list[str] = []
    for raw in text.splitlines():
        if (
            raw[:1] in _COLUMN_ONE_COMMENT
            and is_fortran_comment_line(raw)
            and not _C_ASSIGNMENT_RE.match(raw)
        ):
            if skipped is not None:
                skipped.append(raw)
            continue
        # ESATAN end-of-line comment; a '#' inside a string is kept.
        idx = comment_start(raw) if "#" in raw else -1
        lines.append(raw[:idx] if idx != -1 else raw)
    return "\n".join(lines)


def _include_paths(text: str) -> list[str]:
    """The files the ``$INCLUDE`` lines of *text* name, commented-out ones left out."""
    found: list[str] = []
    if "$INCLUDE" not in text.upper():
        return found
    for line in text.splitlines():
        if "$INCLUDE" not in line.upper() or is_fortran_comment_line(line):
            continue
        cut = comment_start(line)
        found.extend(_INCLUDE_RE.findall(line if cut == -1 else line[:cut]))
    return found


def _log_relocation(old: str, new: Path) -> None:
    log.info(f"$INCLUDE paths under '{old}' are read from '{new}'")


def expand_includes(
    filepath: str | Path,
    *,
    relocate_includes: bool = False,
    _resolver: IncludeResolver | None = None,
    _stack: tuple[Path, ...] = (),
) -> str:
    """Read ``filepath`` and recursively inline every ``$INCLUDE``.

    An include is looked for where it says (see :mod:`pycanha.io.esatan.includes`,
    which also explains *relocate_includes*); one that cannot be found, and an
    include cycle, raise :class:`EsatanParseError`.

    The blanks before an ``$INCLUDE`` that opens its line go with it, as the
    whole line of a C ``#include`` does (the ESATAN manual's analogy): the
    included file's first line keeps its own columns, so a column-1 comment
    of a fixed-form operations block stays a comment, however far the
    ``$INCLUDE`` is indented.
    """
    path = Path(filepath).resolve()
    if path in _stack:
        chain = " -> ".join(str(p) for p in (*_stack, path))
        msg = f"$INCLUDE cycle detected: {chain}"
        raise EsatanParseError(msg)

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        msg = f"could not read ESATAN file {path}: {exc}"
        raise EsatanParseError(msg) from exc

    if "$INCLUDE" not in text.upper():
        return text
    resolver = _resolver
    if resolver is None:
        resolver = IncludeResolver(path, relocate=relocate_includes, on_relocated=_log_relocation)
        resolver.set_root_includes(_include_paths(text))
    new_stack = (*_stack, path)

    def _inliner(number: int) -> Callable[[re.Match[str]], str]:
        """Replaces an $INCLUDE on line *number* with the text it names."""

        def inline(match: re.Match[str]) -> str:
            target = resolver.resolve(match.group(1), path, line=number)
            return expand_includes(target, _resolver=resolver, _stack=new_stack)

        return inline

    # Only an $INCLUDE in the code part of a line is expanded: one after a
    # '#' or on a column-1 comment line is commented out.
    out: list[str] = []
    for number, line in enumerate(text.splitlines(keepends=True), start=1):
        if "$INCLUDE" not in line.upper() or is_fortran_comment_line(line):
            out.append(line)
            continue
        cut = comment_start(line)
        code, comment = (line, "") if cut == -1 else (line[:cut], line[cut:])
        if _INCLUDE_RE.match(code.lstrip(" \t")):
            code = code.lstrip(" \t")
        out.append(_INCLUDE_RE.sub(_inliner(number), code) + comment)
    return "".join(out)
