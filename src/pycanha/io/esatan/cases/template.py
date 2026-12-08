"""What an analysis case needs to know of its template before the analysis file exists.

The thermal analyser takes temperatures in the model's unit, the degree Celsius
unless the template's ``$CONTROL`` block sets ``TABS`` (the absolute zero in
that unit: 273.15 for Celsius, 0 for kelvin).  The source tool writes an analysis
case's environment temperature into the analysis file as the case gives it,
whatever the template's ``TABS`` is, so the temperature it stands for in kelvin
depends on the template.  :func:`template_tabs` finds that ``TABS``.

Only the data blocks are read: a ``TABS`` an operations block assigns at run
time is not.  ``$INCLUDE`` files named inside ``$CONSTANTS`` are followed,
relative to the template's folder when not absolute.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

__all__ = ["CELSIUS_TABS", "TemplateTabs", "template_tabs"]

#: ``TABS`` of a model whose temperatures are in degrees Celsius (the default).
CELSIUS_TABS = 273.15

_TABS = re.compile(r"\bTABS\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?)", re.IGNORECASE)
_INCLUDE = re.compile(r"^\s*\$INCLUDE\s+['\"]?([^'\"]+?)['\"]?\s*$", re.IGNORECASE)
_BLOCK = re.compile(r"^\s*\$([A-Z0-9_]+)", re.IGNORECASE)

#: Include depth followed before giving up (an include cycle ends here).
_MAX_DEPTH = 8

#: The blocks of a model; any other ``$`` keyword opens a sub-block of the one open.
_TOP_BLOCKS = frozenset(
    {
        "MODEL",
        "LOCALS",
        "NODES",
        "CONDUCTORS",
        "CONSTANTS",
        "ARRAYS",
        "EVENTS",
        "SUBROUTINES",
        "INITIAL",
        "EXECUTION",
        "VARIABLES1",
        "VARIABLES2",
        "OUTPUTS",
        "ENDMODEL",
    }
)


@dataclass(frozen=True, kw_only=True)
class TemplateTabs:
    """The template's ``TABS``, and where it is set."""

    value: float
    given: bool
    """False when the template does not set it, so the default holds."""
    source: str = ""
    line: int = 0
    unread: tuple[str, ...] = ()
    """Includes inside ``$CONSTANTS`` that were not found; one of them may set ``TABS``."""


def template_tabs(path: str | Path) -> TemplateTabs:
    """The ``TABS`` the template at *path* sets in its ``$CONTROL`` data block."""
    unread: list[str] = []
    found = _scan(Path(path), unread, depth=0, block=("", ""))
    if found is None:
        return TemplateTabs(value=CELSIUS_TABS, given=False, unread=tuple(unread))
    value, source, line = found
    return TemplateTabs(value=value, given=True, source=source, line=line, unread=tuple(unread))


def _scan(
    path: Path, unread: list[str], *, depth: int, block: tuple[str, str]
) -> tuple[float, str, int] | None:
    """The last ``TABS`` set in *path*'s ``$CONTROL``, with its place.

    *block* is the block and sub-block open where *path* is included.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    found: tuple[float, str, int] | None = None
    top, sub = block
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0]
        include = _INCLUDE.match(line)
        if include is not None:
            if top == "CONSTANTS" and depth < _MAX_DEPTH:
                target = _included(include.group(1), path.parent)
                if target is None:
                    unread.append(include.group(1))
                    continue
                found = _scan(target, unread, depth=depth + 1, block=(top, sub)) or found
            continue
        opened = _BLOCK.match(line)
        if opened is not None:
            name = opened.group(1).upper()
            if name in _TOP_BLOCKS:
                top, sub = name, ""
            else:
                sub = name
            continue
        if top == "CONSTANTS" and sub == "CONTROL":
            match = _TABS.search(line)
            if match is not None:
                text_value = match.group(1).upper().replace("D", "E")
                found = (float(text_value), str(path), number)
    return found


def _included(raw: str, folder: Path) -> Path | None:
    candidate = Path(raw.strip())
    if not candidate.is_absolute():
        candidate = folder / candidate
    return candidate if candidate.is_file() else None
