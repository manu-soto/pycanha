"""Split the text of an operations block into logical statements.

The operations blocks are written in fixed form, as Fortran 77 is:

* columns 1-5 hold an optional statement label, column 6 marks a continuation
  line (any character but a blank or ``0``), the statement is in columns 7 to
  255; a tab counts as eight spaces;
* a ``C``, ``c`` or ``*`` in column 1 makes the whole line a comment, and a
  ``#`` outside a character string starts a comment that runs to the end of
  the line;
* a continuation line may not follow a comment line.

The result is one :class:`LogicalLine` per statement: its label, its text with
the continuations joined and the comments removed, and the line it starts on.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import OpsSyntaxError

__all__ = ["LogicalLine", "logical_lines"]

#: Widest line the language allows, after tabs are replaced.
MAX_COLUMNS = 255
#: Most continuation lines one statement may have.
MAX_CONTINUATIONS = 999

_LABEL_COLUMNS = 5
_TAB = " " * 8


@dataclass(frozen=True, slots=True)
class LogicalLine:
    """One statement as written: its label, text and first line.

    ``refused`` names a source form this package does not read (a statement
    starting before column 7, a string continued on the next line); the
    parser keeps such a statement as refused rather than guess its text.
    """

    text: str
    line: int
    label: int | None = None
    refused: str = ""


def logical_lines(text: str, *, first_line: int = 1, source: str = "") -> list[LogicalLine]:
    """The logical statements of one operations block.

    ``first_line`` is the file line of the block's first text line, so the
    lines carried by statements and errors are file lines.
    """
    joiner = _Joiner(source)
    for offset, physical in enumerate(text.splitlines()):
        joiner.feed(physical, first_line + offset)
    joiner.flush()
    return joiner.out


class _Joiner:
    """Collects physical lines into logical statements."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.out: list[LogicalLine] = []
        self.pieces: list[str] = []
        self.label: int | None = None
        self.start = 0
        self.quote = ""
        self.continuations = 0
        self.after_comment = True
        self.refused = ""

    def flush(self) -> None:
        if self.pieces:
            text = "".join(self.pieces).strip()
            self.out.append(LogicalLine(text, self.start, self.label, self.refused))
            self.pieces.clear()

    def feed(self, physical: str, line: int) -> None:
        raw = physical.replace("\t", _TAB).rstrip()
        if len(raw) > MAX_COLUMNS:
            msg = f"line is {len(raw)} columns wide; the limit is {MAX_COLUMNS}"
            raise OpsSyntaxError(msg, code="OPS_LINE_TOO_LONG", line=line, source=self.source)
        if not raw or raw[0] in "Cc*":
            self.after_comment = True
            return
        continued = len(raw) > _LABEL_COLUMNS and raw[_LABEL_COLUMNS] not in " 0#"
        fixed, body, quote_after = _split_fields(raw, self.quote if continued else "")
        if fixed is None or (not continued and not body.strip() and not fixed.strip()):
            # A comment line, or a comment starting in columns 1-6.
            self.after_comment = True
            return
        if continued:
            self._continue(fixed, line)
        else:
            self.flush()
            self.label, self.refused = _label(fixed, line, self.source)
            if self.refused:
                body = raw.strip()
            elif not body.strip():
                msg = f"label {self.label} has no statement"
                raise OpsSyntaxError(msg, line=line, source=self.source)
            self.start = line
            self.continuations = 0
        self.pieces.append(body)
        self.quote = quote_after
        self.after_comment = False

    def _continue(self, fixed: str, line: int) -> None:
        if self.after_comment or not self.pieces:
            msg = "a continuation line must follow the line it continues"
            raise OpsSyntaxError(msg, line=line, source=self.source)
        if fixed.strip():
            msg = "a continuation line has no label"
            raise OpsSyntaxError(msg, line=line, source=self.source)
        if self.quote:
            # Fixed form pads a line with blanks to its last column, and those
            # blanks would belong to the string; how many is not settled, so
            # the statement is refused rather than guessed.
            self.refused = "character string continued on the next line"
        self.continuations += 1
        if self.continuations > MAX_CONTINUATIONS:
            msg = f"more than {MAX_CONTINUATIONS} continuation lines"
            raise OpsSyntaxError(msg, line=line, source=self.source)


def _split_fields(raw: str, quote: str) -> tuple[str | None, str, str]:
    """Label field and statement text of one line, without its ``#`` comment.

    Returns ``(None, "", "")`` when the comment starts in columns 1-6.  The
    third item is the quote still open at the end of the line (``""`` if
    none), which a continuation line starts inside of.
    """
    fixed = raw[:_LABEL_COLUMNS]
    hash_at = fixed.find("#")
    if hash_at != -1 or raw[_LABEL_COLUMNS : _LABEL_COLUMNS + 1] == "#":
        before = fixed[:hash_at] if hash_at != -1 else fixed
        if before.strip():
            return before, "", ""
        return None, "", ""
    body = raw[_LABEL_COLUMNS + 1 :]
    for i, char in enumerate(body):
        if quote:
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char == "#":
            return fixed, body[:i], ""
    return fixed, body, quote


def _label(fixed: str, line: int, source: str) -> tuple[int | None, str]:
    """The label in columns 1-5, or the refusal of text that is not a label."""
    digits = fixed.replace(" ", "")
    if not digits:
        return None, ""
    if not digits.isdigit():
        return None, "statement before column 7"
    value = int(digits)
    if value == 0:
        raise OpsSyntaxError("a statement label cannot be zero", line=line, source=source)
    return value, ""
