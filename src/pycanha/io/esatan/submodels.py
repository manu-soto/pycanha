"""Submodels of an ESATAN analysis file, joined into one model.

An ESATAN-TMS model may hold submodels: a ``$MODEL`` ... ``$ENDMODEL`` inside
another one numbers its own nodes and names its own local constants, user
constants, arrays and aliases (ESATAN-TMS user manual, section 3.1).  The model
that holds submodels joins them in two ways: a supernode merges nodes of its
submodels into one node of its own (``D1 = 'JOINT' = PANEL:3 + BOX:4, T = 0.0;``),
and a conductor names a node of a submodel by its concatenated name
(``GL(PANEL:1, BOX:2) = 0.25;``).  Entities, constants and arrays of a submodel
are named the same way (``C:MID:LEAF:12``, ``MID:LEAF:QX``).  Only as much of
the concatenation as names one submodel is needed (``LEAF:12``).

pycanha's model has one set of node numbers and one set of names, so the reader
first writes such a file as one model, the way ESATAN-TMS joins the submodels
into one network (:func:`flatten`):

* every submodel's nodes, conductors, constants, arrays, local constants and
  aliases go into the blocks of the main model; a name a submodel defines is
  written ``PATH__NAME`` (``PANEL__QP``, ``MID__LEAF__QX``), and so are its
  references;
* node numbers are kept when no two nodes left in the model share one;
  otherwise each submodel's numbers are moved up by its own multiple of the
  first power of ten above every node number of the file, in the order the
  submodels are written (with numbers below 100, PANEL's node 1 is 101 and
  BOX's node 1 is 201); ``numbering`` chooses;
* a supernode's constituents leave the model, their conductors are the
  supernode's, and a conductor between two constituents of one supernode is
  dropped, as in ESATAN-TMS;
* the ``$SUBROUTINES``, ``$INITIAL``, ``$VARIABLES1`` and ``$VARIABLES2`` blocks
  of the submodels come before the main model's, in the order ESATAN-TMS calls
  them (the innermost first); ESATAN-TMS makes a subroutine of each, with its
  own labels and local variables, and :func:`split_operations` gives them one by
  one; a submodel's ``$EXECUTION`` and ``$OUTPUTS`` are ignored, as ESATAN-TMS
  ignores them;
* a routine of a submodel's ``$SUBROUTINES`` is written ``PATH__NAME`` too: two
  models may each have their own ``HEAT``, and the main model calls that of a
  submodel ``PANEL:HEAT``;
* a submodel defined by ``$REPEAT name`` is a copy of that submodel, with the unit its ``$MODEL``
  line names; one named on the copy's own line changes nothing, in ESATAN-TMS either.

What ESATAN-TMS refuses is reported by name: a view factor between submodels,
a name of another model used without its concatenation, a constituent of a
supernode named above the model that defines the supernode.  A submodel written
after the blocks of the model that holds it, or a model copied from outside the
file (``$ELEMENT``, ``$EXTERNAL``, ``$VIRTUAL``), stops the read.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING, Final, Literal

from .errors import EsatanParseError
from .preprocessor import comment_start, is_fortran_comment_line, strip_data_comments

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

__all__ = [
    "Flattened",
    "Message",
    "Numbering",
    "core_syntax",
    "flatten",
    "model_count",
    "split_operations",
]

#: How the node numbers of the submodels are chosen: ``"auto"`` keeps them
#: when no two nodes left in the model share a number and moves them up
#: otherwise; ``"keep"`` keeps them (two nodes with one number stop the read);
#: ``"offset"`` moves every submodel's numbers up; a mapping gives the number
#: each submodel's numbers are moved up by, keyed by the submodel's
#: concatenated name below the main model (``{"PANEL": 1000, "MID:LEAF": 5000}``;
#: a submodel left out is not moved).
type Numbering = Literal["auto", "keep", "offset"] | Mapping[str, int]

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
# A line whose first non-blank character is '$' holds a keyword.
_KEYWORD_LINE_RE = re.compile(r"^[ \t]*\$([A-Za-z][A-Za-z0-9_]*)(.*)$")
_MODEL_LINE_RE = re.compile(r"^[ \t]*\$MODEL\b", re.IGNORECASE | re.MULTILINE)
# Keywords that open a section inside a block rather than a block.
_SECTION_KEYWORDS: Final[frozenset[str]] = frozenset(
    {"$REAL", "$INTEGER", "$CHARACTER", "$TABLE", "$CONTROL", "$TIMESTEP", "$OUTPUT", "$INCLUDE"}
)
# Implicit model definitions: copies of another model.
_COPY_KEYWORDS: Final[frozenset[str]] = frozenset({"$ELEMENT", "$EXTERNAL", "$VIRTUAL"})
_REPEATABLE: Final[frozenset[str]] = frozenset(
    {"$CONSTANTS", "$ARRAYS", "$SUBROUTINES", "$INITIAL", "$EXECUTION", "$VARIABLES1"}
    | {"$VARIABLES2", "$OUTPUTS"}
)
# The operations blocks a submodel adds to the model, in ESATAN-TMS's order.
_JOINED_OPERATIONS: Final[tuple[str, ...]] = (
    "$SUBROUTINES",
    "$INITIAL",
    "$VARIABLES1",
    "$VARIABLES2",
)
# The operations blocks ESATAN-TMS reads in the main model only.
_MAIN_ONLY: Final[tuple[str, ...]] = ("$EXECUTION", "$OUTPUTS")
_OPERATIONS: Final[frozenset[str]] = frozenset({*_JOINED_OPERATIONS, *_MAIN_ONLY, "$EVENTS"})
_TYPE_HEADER_RE = re.compile(
    r"^[ \t]*\$(REAL|INTEGER|CHARACTER|TABLE|CONTROL)\b[^\n]*$", re.IGNORECASE | re.MULTILINE
)
# The node entities that a number follows (T12) or that name a node (T:SUB:12).
_ENTITIES: Final[tuple[str, ...]] = tuple(
    sorted(
        {
            *("T", "C", "QA", "QE", "QI", "QS", "QR", "A", "ALP", "EPS"),
            *("QAI", "QEI", "QSI", "FX", "FY", "FZ"),
            # fluid nodes
            *("FD", "FL", "P", "FE", "FF", "FQ", "FM", "FH", "FR", "FT", "VQ"),
            *("FRG", "FLA", "VOL", "PHI", "FW", "CMP", "VDT", "FST"),
        },
        key=lambda name: (-len(name), name),
    )
)
_ENTITY_SET: Final[frozenset[str]] = frozenset(_ENTITIES)
_CONDUCTOR_KINDS = r"GL|GR|GF|GV|GP|M"
# What the scanner looks at in an expression: text it leaves alone (strings,
# unit designators, comments), a conductor reference, a concatenation, a
# numbered node entity, a name.
_SCAN_RE = re.compile(
    r"(?P<skip>'(?:[^']|'')*'?|\"[^\"\n]*\"?|\[[^\]\n]*\]|#[^\n]*)"
    rf"|(?P<cond>(?<![\w.:])(?P<kind>{_CONDUCTOR_KINDS})"
    rf"(?:\s*:\s*(?P<ccname>{_NAME}(?:\s*:\s*{_NAME})*)\s*:)?\s*\()"
    rf"|(?P<chain>(?<![\w.:]){_NAME}(?:\s*:\s*(?:{_NAME}|\d+))+)"
    rf"|(?P<entity>(?<![\w.:])(?P<ename>{'|'.join(_ENTITIES)})(?P<number>\d+)(?![\w.]))"
    rf"|(?P<name>(?<![\w.:]){_NAME})",
    re.IGNORECASE,
)
_DIGITS_RE = re.compile(r"\d+")
_FORMAT_RE = re.compile(r"^[ \t]*\d+[ \t]+FORMAT[ \t]*\(", re.IGNORECASE)
# A routine the compiler takes as it is: its names are no entities of the model.
_FORTRAN_ROUTINE_RE = re.compile(
    r"^(?!\s*!).*\b(?:SUBROUTINE|FUNCTION)\b.*\bLANG\s*=\s*FORTRAN\b", re.IGNORECASE
)
_ROUTINE_END_RE = re.compile(r"^\s*END\s*(?:(?:SUBROUTINE|FUNCTION)\b.*)?$", re.IGNORECASE)
_REF_RE = re.compile(rf"^\s*((?:{_NAME}\s*:\s*)*)(\d+|{_NAME})\s*$")
_NODE_HEAD_RE = re.compile(r"^(\s*)([DBXFJKRH])(\s*)(\d+)\b", re.IGNORECASE)
_LABEL_RE = re.compile(r"\s*=\s*'(?:[^']|'')*'")
_CONSTITUENT = rf"{_NAME}(?:\s*:\s*{_NAME})*\s*:\s*(?:\d+|{_NAME})"
_SUPERNODE_SUM_RE = re.compile(rf"\s*=\s*({_CONSTITUENT}(?:\s*\+\s*{_CONSTITUENT})*)\s*(?=,|$)")
_CONDUCTOR_HEAD_RE = re.compile(rf"^\s*({_CONDUCTOR_KINDS})\s*\(", re.IGNORECASE)
_ALIAS_RE = re.compile(rf"^\s*({_NAME})\s*=\s*([DF])\s*(\d+)\s*$", re.IGNORECASE)
_DEFINITION_NAME_RE = re.compile(
    rf"^\s*(?:(?:REAL|INTEGER|CHARACTER|LOGICAL|DOUBLE\s+PRECISION)\s*\*\s*)?({_NAME})"
    r"\s*(?=[(=/])",
    re.IGNORECASE,
)
_INTEGER_LITERAL_RE = re.compile(r"^\s*[+-]?\d+\s*$")
_REAL_LITERAL_RE = re.compile(r"^\s*[+-]?\s*(?:\d+\.?\d*|\.\d+)(?:[EeDd][+-]?\d+)?\s*$")
_TEMP_RE = re.compile(r"^\s*TEMP\s*=\s*([A-Za-z])\s*$", re.IGNORECASE)
# A type statement of an operations block, and the names it declares.
_DECLARATION_RE = re.compile(
    r"^[ \t]*(?:INTEGER|REAL|DOUBLE[ \t]+PRECISION|LOGICAL|CHARACTER(?:[ \t]*\*[ \t]*\d+)?"
    r"|DIMENSION|EXTERNAL)\b([^\n]*)$",
    re.IGNORECASE | re.MULTILINE,
)
# Words of a deck that are no user name (array sizes, the undefined value, the
# submodel designators of library calls).
_RESERVED: Final[frozenset[str]] = frozenset({"SIZE", "DEFERRED", "U", "CURRENT", "ONLY"})
# Names a concatenation may end with that name a block or a designator, not an entity.
_BLOCK_NAMES: Final[frozenset[str]] = frozenset({"VARIABLES1", "VARIABLES2", "INITIAL", "ONLY"})
# The comment line before the operations of one model in a joined block: the
# submodel's place in Flattened.submodels, from 1; 0 for the main model.
_PART_MARK = "C ---- operations of model {} ----"
_PART_RE = re.compile(r"^C ---- operations of model (\d+) ----$", re.MULTILINE)
_ROUTINE_RE = re.compile(
    r"^[ \t]*(?:(?:INTEGER|REAL|DOUBLE[ \t]*PRECISION|LOGICAL|CHARACTER(?:[ \t]*\*[ \t]*\d+)?)"
    rf"[ \t]+)?(?:SUBROUTINE|FUNCTION)[ \t]+({_NAME})(?:\s*\(([^)\n]*)\))?",
    re.IGNORECASE | re.MULTILINE,
)
_UNTYPED_FUNCTION_RE = re.compile(rf"^([ \t]*)(FUNCTION[ \t]+({_NAME}))", re.IGNORECASE)
_MAX_NODE_NUMBER: Final[int] = 2**31 - 1
_SEPARATOR = "__"


@dataclass(frozen=True)
class Message:
    """A diagnostic of the join, for the reader's collector."""

    severity: Literal["info", "warning", "error"]
    code: str
    text: str


@dataclass(frozen=True)
class Flattened:
    """An analysis file with submodels, written as one model."""

    text: str
    """The file as one model."""
    submodels: tuple[str, ...]
    """Every submodel by its concatenated name below the main model, in file order."""
    node_numbers: dict[str, int]
    """``"PANEL:3"`` -> the node's number in the model; a constituent of a
    supernode -> the supernode's number.  The main model's nodes keep theirs."""
    supernodes: dict[int, tuple[str, ...]]
    """A supernode's number -> its constituents, as ``"PANEL:3"``."""
    names: dict[str, str]
    """``"PANEL:QP"`` -> the name a constant, array, local constant or alias of
    a submodel has in the model (``"PANEL__QP"``)."""
    offsets: dict[str, int]
    """Each submodel -> what its node numbers were moved up by (0: kept)."""
    messages: tuple[Message, ...]
    core_names: dict[str, str] = field(default_factory=dict)
    """Each submodel -> the name of the pycanha-core submodel its nodes go to:
    the concatenated name joined by ``__``, in lower case (``"MID:LEAF"`` ->
    ``"mid__leaf"``; the core has no nested submodels)."""
    placements: tuple[tuple[str, int, int], ...] = ()
    """Each node left in a submodel: (submodel, its number there, its number
    in the one-model text)."""
    flat_labels: dict[int, str] = field(default_factory=dict)
    """A number of the one-model text that belongs to a submodel node -> that
    node as pycanha-core writes it (``"panel:3"``)."""
    core_labels: dict[str, str] = field(default_factory=dict)
    """``"PANEL:3"`` -> the node as pycanha-core writes it once the nodes are
    in their submodels: ``"panel:3"``, or the supernode it went into
    (``"1"`` for a supernode of the main model)."""
    conductor_models: dict[tuple[str, int, int], str] = field(default_factory=dict)
    """A conductor whose nodes are not both of the model that defines it, by
    its numbers in the one-model text in ascending order -> that model, ``""``
    for the main one."""
    shared_conductors: dict[tuple[str, int, int], list[str]] = field(default_factory=dict)
    """The parallel conductors that more than one model defines, numbered like
    those, -> the model of each, in the order of the text."""


def model_count(text: str) -> int:
    """How many ``$MODEL`` keyword lines ``text`` holds."""
    return len(_MODEL_LINE_RE.findall(text))


# ------------------------------------------------------------------ the tree


@dataclass(eq=False)
class _Block:
    keyword: str
    line: str
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass(eq=False)
class _Model:
    name: str
    options: str
    line: int
    parent: _Model | None
    title: list[str] = field(default_factory=list)
    blocks: list[_Block] = field(default_factory=list)
    children: list[_Model] = field(default_factory=list)
    repeat: str | None = None
    # The options of a $REPEAT model's own line; ``options`` are those of the model it copies.
    copy_options: str | None = None
    end_line: int = 0
    end_text: str = ""
    path: tuple[str, ...] = ()
    # What the model defines, filled by _Scope analysis.
    nodes: dict[int, str] = field(default_factory=dict)
    # Aliases by their name as written: ESATAN-TMS tells them apart by case.
    aliases: dict[str, int] = field(default_factory=dict)
    defined: dict[str, str] = field(default_factory=dict)
    # The names defined after one of ``defined`` that differs only in case.
    respelled: set[str] = field(default_factory=set)
    routines: set[str] = field(default_factory=set)
    integer_locals: dict[str, int] = field(default_factory=dict)
    declared: set[str] = field(default_factory=set)
    supernodes: dict[int, list[str]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return ":".join(self.path) if self.path else self.name

    def walk(self) -> Iterator[_Model]:
        """This model and every submodel, in file order (pre-order)."""
        yield self
        for child in self.children:
            yield from child.walk()

    def post_order(self) -> Iterator[_Model]:
        """Every submodel before the model that holds it."""
        for child in self.children:
            yield from child.post_order()
        yield self

    def is_ancestor_of(self, other: _Model) -> bool:
        model = other.parent
        while model is not None:
            if model is self:
                return True
            model = model.parent
        return False


def _keyword_line(line: str) -> tuple[str, str] | None:
    match = _KEYWORD_LINE_RE.match(line)
    if match is None:
        return None
    rest = match.group(2)
    hash_at = rest.find("#")
    if hash_at >= 0:
        rest = rest[:hash_at]
    return "$" + match.group(1).upper(), rest


class _TreeReader:
    """Reads a file's lines into its model tree."""

    def __init__(self) -> None:
        self.preamble: list[str] = []
        self.trailing: list[str] = []
        self.stack: list[_Model] = []
        self.main: _Model | None = None

    def read(self, text: str) -> tuple[list[str], _Model, list[str]]:
        """The lines before the main model, its model tree, the lines after it."""
        for number, line in enumerate(text.split("\n"), start=1):
            self._line(number, line)
        if self.stack:
            msg = f"$MODEL {self.stack[-1].name} (line {self.stack[-1].line}) has no $ENDMODEL"
            raise EsatanParseError(msg)
        if self.main is None:
            msg = "no $MODEL line"
            raise EsatanParseError(msg)
        return self.preamble, self.main, self.trailing

    def _line(self, number: int, line: str) -> None:
        if self.main is not None and not self.stack:
            self.trailing.append(line)
            return
        keyword = _keyword_line(line)
        word, rest = keyword if keyword is not None else ("", "")
        if word == "$MODEL":
            self._open(number, rest)
        elif not self.stack:
            self.preamble.append(line)
        elif word == "$ENDMODEL":
            current = self.stack.pop()
            current.end_line = number
            current.end_text = line
        elif word in ("$REPEAT", *_COPY_KEYWORDS):
            self._copy(word, rest)
        elif word and word not in _SECTION_KEYWORDS:
            self.stack[-1].blocks.append(_Block(word, line))
        elif self.stack[-1].blocks:
            self.stack[-1].blocks[-1].lines.append(line)
        else:
            self.stack[-1].title.append(line)

    def _open(self, number: int, rest: str) -> None:
        name, _, options = rest.strip().partition(",")
        name = name.strip()
        if not re.fullmatch(_NAME, name):
            msg = f"line {number}: $MODEL without a model name"
            raise EsatanParseError(msg)
        parent = self.stack[-1] if self.stack else None
        if parent is not None and (parent.blocks or parent.repeat):
            msg = (
                f"line {number}: $MODEL {name} comes after the blocks of {parent.name}; "
                "ESATAN-TMS reads a submodel only before the blocks of the model that holds it"
            )
            raise EsatanParseError(msg)
        model = _Model(name, options.strip(), number, parent)
        if parent is None:
            self.main = model
        else:
            parent.children.append(model)
        self.stack.append(model)

    def _copy(self, word: str, rest: str) -> None:
        current = self.stack[-1]
        if word != "$REPEAT":
            msg = (
                f"{word} defines the model {current.name} as a copy of a model outside the file; "
                "only $REPEAT of a submodel of the file is read"
            )
            raise EsatanParseError(msg)
        if current.parent is None:
            msg = f"$REPEAT makes the main model {current.name} a copy of another one"
            raise EsatanParseError(msg)
        current.repeat = rest.strip()


def _set_paths(model: _Model) -> None:
    model.path = () if model.parent is None else (*model.parent.path, model.name)
    seen: dict[str, _Model] = {}
    for child in model.children:
        key = child.name.upper()
        if key in seen:
            msg = (
                f"{model.name} holds two submodels named {child.name}; ESATAN-TMS needs the "
                "names of the submodels of one model to differ"
            )
            raise EsatanParseError(msg)
        seen[key] = child
        _set_paths(child)


def _find_submodel(scope: _Model, names: list[str]) -> list[_Model]:
    """The submodels of ``scope`` whose concatenated name below it ends with ``names``."""
    wanted = [name.upper() for name in names]
    found = []
    for model in scope.walk():
        if model is scope:
            continue
        below = [name.upper() for name in model.path[len(scope.path) :]]
        if below[-len(wanted) :] == wanted:
            found.append(model)
    return found


def _expand_repeats(main: _Model) -> None:
    """Give every ``$REPEAT`` submodel a copy of the submodel it names."""
    for model in list(main.walk()):
        if model.repeat is None:
            continue
        if model.blocks or model.children:
            msg = f"$MODEL {model.name}: $REPEAT is not the only thing the model holds"
            raise EsatanParseError(msg)
        holder = model.parent
        if holder is None:  # _TreeReader refuses $REPEAT in the main model
            continue
        names = [name.strip() for name in model.repeat.split(":")]
        candidates = [
            found
            for found in _find_submodel(holder, names)
            if found is not model and found.end_line and found.end_line < model.line
        ]
        if len(candidates) != 1:
            what = "no" if not candidates else "more than one"
            msg = (
                f"$MODEL {model.name}: $REPEAT {model.repeat} names {what} submodel of "
                f"{holder.name} defined before it"
            )
            raise EsatanParseError(msg)
        source = candidates[0]
        model.title = list(source.title)
        model.copy_options, model.options = model.options, source.options
        model.blocks = copy.deepcopy(source.blocks)
        model.children = [_copy_model(child, model) for child in source.children]
        model.repeat = None


def _copy_model(source: _Model, parent: _Model) -> _Model:
    model = _Model(source.name, source.options, source.line, parent)
    model.title = list(source.title)
    model.blocks = copy.deepcopy(source.blocks)
    model.end_line = source.end_line
    model.children = [_copy_model(child, model) for child in source.children]
    return model


# ----------------------------------------------------------- text helpers


def _split_top_level(text: str, separator: str) -> list[str]:
    """``text`` split at ``separator`` outside strings, brackets and parentheses."""
    parts: list[str] = []
    depth = 0
    quote = ""
    start = 0
    for index, char in enumerate(text):
        if quote:
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char in "([":
            depth += 1
        elif char in ")]":
            depth = max(depth - 1, 0)
        elif char == separator and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


def _sections(text: str) -> list[tuple[str, str]]:
    """``text`` split at its type headers: (header line or '', the text under it)."""
    out: list[tuple[str, str]] = []
    start = 0
    header = ""
    for match in _TYPE_HEADER_RE.finditer(text):
        out.append((header, text[start : match.start()]))
        header = match.group(0)
        start = match.end()
    out.append((header, text[start:]))
    return out


def _temperature_unit(options: str) -> str | None:
    """The unit ``TEMP = unit`` of a ``$MODEL`` line's options names, if any."""
    for option in _split_top_level(options, ","):
        match = _TEMP_RE.match(option)
        if match is not None:
            return match.group(1).upper()
    return None


def _header_type(header: str) -> str:
    match = _TYPE_HEADER_RE.match(header)
    return match.group(1).upper() if match is not None else ""


def _matching_parenthesis(text: str, open_at: int) -> int:
    """Index of the ')' that closes the '(' at ``open_at``, or -1."""
    depth = 0
    quote = ""
    for index in range(open_at, len(text)):
        char = text[index]
        if quote:
            if char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
        elif char == "\n" and text[index - 1 : index] == ";":
            return -1
    return -1


def _statements(text: str) -> list[list[str]]:
    """The lines of an operations block, each statement's together; a comment line is one."""
    found: list[list[str]] = []
    follows = False
    for line in text.split("\n"):
        if follows and _continuation(line)[1] is not None:
            found[-1].append(line)
        else:
            found.append([line])
            follows = not is_fortran_comment_line(line)
    return found


def _joined(lines: Sequence[str]) -> list[str]:
    """What each line of a statement adds to its text: the first with its label, if any."""
    first, *others = lines
    bodies = (_continuation(line)[1] or "" for line in others)
    return [_without_comment(first).rstrip(), *(body.rstrip() for body in bodies)]


def _continuation(line: str) -> tuple[str, str | None]:
    """A continuation line's first six columns and its statement text; ``None`` if it is none."""
    line = line.replace("\t", " " * 8)
    if is_fortran_comment_line(line) or line[:5].strip() or line[5:6] in ("", " ", "0", "#"):
        return line, None
    return line[:6], _without_comment(line[6:])


def _without_comment(code: str) -> str:
    """``code`` without its ``#`` comment."""
    at = comment_start(code)
    return code if at == -1 else code[:at]


# ------------------------------------------------------------------ the join


@dataclass(frozen=True)
class _Ref:
    """A node reference resolved to its node, after the supernodes."""

    model: _Model
    number: int
    merged: bool


class _Joiner:
    """Writes a model tree as one model; one instance per file."""

    def __init__(self, main: _Model, numbering: Numbering) -> None:
        self.main = main
        self.numbering = numbering
        self.messages: list[Message] = []
        # (model, node) -> (the supernode it is merged into, the model of the supernode).
        self.merged: dict[tuple[_Model, int], tuple[tuple[_Model, int], _Model]] = {}
        self.offsets: dict[_Model, int] = {}
        # The number in the joined model -> the submodel's node that has it.
        self.placed: dict[int, tuple[_Model, int]] = {}
        # A number that no node of the joined model has.
        self.no_node = _MAX_NODE_NUMBER
        self.mangled: dict[tuple[_Model, str], str] = {}
        self.alias_mangled: dict[tuple[_Model, str], str] = {}
        self.foreign: set[str] = set()
        self.main_unit = "C"
        self.internal_dropped = 0
        self.conductor_models: dict[tuple[str, int, int], str] = {}
        self.conductor_scopes: dict[tuple[str, int, int], list[str]] = {}

    # -- messages

    def info(self, code: str, text: str) -> None:
        self.messages.append(Message("info", code, text))

    def warning(self, code: str, text: str) -> None:
        self.messages.append(Message("warning", code, text))

    def error(self, code: str, text: str) -> None:
        message = Message("error", code, text)
        if message not in self.messages:
            self.messages.append(message)

    # -- what each model defines

    def analyse(self) -> None:
        names: set[str] = set()
        for model in self.main.walk():
            self._analyse_model(model)
            names.update(model.defined)
        for model in self.main.walk():
            for upper, written in model.defined.items():
                if model is self.main:
                    self.mangled[model, upper] = written
                    continue
                mangled = _SEPARATOR.join((*model.path, written))
                while mangled.upper() in names:
                    mangled += "_"
                names.add(mangled.upper())
                self.mangled[model, upper] = mangled
            if model is not self.main:
                for alias in model.aliases:
                    self.alias_mangled[model, alias] = _SEPARATOR.join((*model.path, alias))
                for routine in model.routines - model.defined.keys():
                    self.mangled[model, routine] = _SEPARATOR.join((*model.path, routine))
        self.foreign = {upper for model in self.main.walk() for upper in model.defined}
        self.main_unit = _temperature_unit(self.main.options) or "C"

    def _analyse_model(self, model: _Model) -> None:
        last: dict[str, _Block] = {}
        for block in model.blocks:
            if block.keyword in last and block.keyword not in _REPEATABLE and model.parent:
                self.error(
                    "DECK_REPEATED_BLOCK",
                    f"submodel {model.label}: {block.keyword} appears more than once, which "
                    "ESATAN-TMS refuses; the last one is read",
                )
            last[block.keyword] = block
        for block in model.blocks:
            keyword = block.keyword
            if keyword in _OPERATIONS:
                self._analyse_operations(model, block)
            elif keyword in ("$CONSTANTS", "$ARRAYS") or last.get(keyword) is block:
                # Of $LOCALS, $NODES and $ALIAS, ESATAN-TMS reads the last one.
                text = strip_data_comments(block.text)
                if keyword == "$NODES":
                    self._analyse_nodes(model, text)
                elif keyword == "$ALIAS":
                    found = map(_ALIAS_RE.match, _split_top_level(text, ";"))
                    model.aliases.update({m.group(1): int(m.group(3)) for m in found if m})
                elif keyword in ("$LOCALS", "$CONSTANTS", "$ARRAYS"):
                    self._analyse_names(model, keyword, text)

    @staticmethod
    def _analyse_operations(model: _Model, block: _Block) -> None:
        """The routines of the block, and the names its statements declare or are given."""
        for lines in _statements(block.text):
            statement = "".join(_joined(lines))
            declared = [match.group(1) for match in _DECLARATION_RE.finditer(statement)]
            if block.keyword == "$SUBROUTINES":
                for match in _ROUTINE_RE.finditer(statement):
                    model.routines.add(match.group(1).upper())
                    declared += [match.group(2) or ""]
            for names in declared:
                found = re.findall(rf"({_NAME})(?:\s*\([^)]*\))?", names)
                model.declared.update(name.upper() for name in found)

    @staticmethod
    def _analyse_names(model: _Model, keyword: str, text: str) -> None:
        """The names a ``$LOCALS``, ``$CONSTANTS`` or ``$ARRAYS`` block defines."""
        for header, section in _sections(text):
            if _header_type(header) == "CONTROL":
                continue
            for definition in _split_top_level(section, ";"):
                match = _DEFINITION_NAME_RE.match(definition)
                if match is None:
                    continue
                name = match.group(1)
                if model.defined.setdefault(name.upper(), name) != name:
                    model.respelled.add(name)
                value = definition.split("=", 1)[1] if "=" in definition else ""
                if keyword == "$LOCALS" and _INTEGER_LITERAL_RE.match(value):
                    model.integer_locals[name.upper()] = int(value)

    def _analyse_nodes(self, model: _Model, text: str) -> None:
        for definition in _split_top_level(text, ";"):
            head = _NODE_HEAD_RE.match(definition)
            if head is None:
                continue
            number = int(head.group(4))
            model.nodes[number] = head.group(2).upper()
            rest = definition[head.end() :]
            label = _LABEL_RE.match(rest)
            if label is not None:
                rest = rest[label.end() :]
            total = _SUPERNODE_SUM_RE.match(rest)
            if total is not None:
                model.supernodes[number] = [
                    re.sub(r"\s+", "", part) for part in total.group(1).split("+")
                ]

    # -- supernodes and node numbers

    def merge_supernodes(self) -> None:
        for model in self.main.post_order():
            for number, constituents in model.supernodes.items():
                if model.nodes[number] not in "DBX":
                    self.error(
                        "DECK_SUPERNODE_NOT_READ",
                        f"{self._where(model)}: node {number} is a fluid node made of "
                        "constituents; ESATAN-TMS makes supernodes of thermal nodes only",
                    )
                    continue
                for written in constituents:
                    ref = self.resolve_node(model, written, f"supernode {number}")
                    if ref is None:
                        continue
                    key = (ref.model, ref.number)
                    if ref.model is model and ref.number == number:
                        continue
                    if ref.model.nodes[ref.number] not in "DBX":
                        self.error(
                            "DECK_SUPERNODE_NOT_READ",
                            f"{self._where(model)}: supernode {number}: {written} is a fluid "
                            "node, which ESATAN-TMS does not merge",
                        )
                        continue
                    if key in self.merged:
                        self.error(
                            "DECK_SUPERNODE_NOT_READ",
                            f"{self._where(model)}: supernode {number}: {written} is already "
                            "a constituent of another supernode; it stays in that one",
                        )
                        continue
                    self.merged[key] = ((model, number), model)

    def number(self) -> None:
        survivors = [
            (model, number)
            for model in self.main.walk()
            for number in model.nodes
            if (model, number) not in self.merged
        ]
        submodels = [model for model in self.main.walk() if model is not self.main]
        written_max = max(
            (number for model in self.main.walk() for number in model.nodes), default=0
        )
        step = 10 ** len(str(written_max))
        mode = self.numbering
        if isinstance(mode, str):
            if mode not in ("auto", "keep", "offset"):
                msg = (
                    f"submodel_numbers must be 'auto', 'keep', 'offset' or a mapping, not {mode!r}"
                )
                raise ValueError(msg)
            clashes = self._clashes(survivors, dict.fromkeys(submodels, 0))
            if mode == "offset" or (mode == "auto" and clashes):
                self.offsets = {model: step * (k + 1) for k, model in enumerate(submodels)}
            else:
                if clashes:
                    raise EsatanParseError(self._clash_text(clashes, "submodel_numbers='keep'"))
                self.offsets = dict.fromkeys(submodels, 0)
        else:
            by_label = {model.label.upper(): model for model in submodels}
            unknown = [key for key in mode if re.sub(r"\s+", "", key).upper() not in by_label]
            if unknown:
                msg = f"submodel_numbers names no submodel of the file: {', '.join(unknown)}"
                raise ValueError(msg)
            given = {re.sub(r"\s+", "", key).upper(): int(value) for key, value in mode.items()}
            self.offsets = {model: given.get(model.label.upper(), 0) for model in submodels}
            clashes = self._clashes(survivors, self.offsets)
            if clashes:
                raise EsatanParseError(self._clash_text(clashes, "these submodel_numbers"))
        self.offsets[self.main] = 0
        self.placed = {
            self.offsets[model] + number: (model, number)
            for model, number in survivors
            if model is not self.main
        }
        while self.no_node in self.placed or self.no_node in self.main.nodes:
            self.no_node -= 1
        highest = max((self.offsets[m] + n for m, n in survivors), default=0)
        if highest > _MAX_NODE_NUMBER:
            msg = (
                f"node number {highest} is above the largest a model holds ({_MAX_NODE_NUMBER}); "
                "give submodel_numbers a mapping of smaller offsets"
            )
            raise EsatanParseError(msg)
        moved = {model.label: offset for model, offset in self.offsets.items() if offset}
        if moved:
            listed = ", ".join(f"{label} +{offset}" for label, offset in moved.items())
            self.info(
                "DECK_SUBMODELS_JOINED",
                f"{len(submodels)} submodels joined into the model; their node numbers are moved "
                f"up ({listed}); reader.submodel_nodes gives each node's number",
            )
        else:
            self.info(
                "DECK_SUBMODELS_JOINED",
                f"{len(submodels)} submodels joined into the model with their node numbers",
            )

    def _clashes(
        self, survivors: list[tuple[_Model, int]], offsets: dict[_Model, int]
    ) -> list[tuple[int, list[_Model]]]:
        owners: dict[int, list[_Model]] = {}
        for model, number in survivors:
            owners.setdefault(offsets.get(model, 0) + number, []).append(model)
        return [(number, models) for number, models in owners.items() if len(models) > 1]

    def _clash_text(self, clashes: list[tuple[int, list[_Model]]], what: str) -> str:
        listed = "; ".join(
            f"{number} in {', '.join(model.label for model in models)}"
            for number, models in clashes[:5]
        )
        more = f" and {len(clashes) - 5} more" if len(clashes) > 5 else ""
        return (
            f"with {what}, nodes of different models share a number: {listed}{more}; "
            "submodel_numbers='auto' or 'offset' moves them apart"
        )

    def global_number(self, model: _Model, number: int) -> int:
        key = (model, number)
        while key in self.merged:
            key = self.merged[key][0]
        return self.offsets[key[0]] + key[1]

    # -- references

    def resolve_node(self, scope: _Model, written: str, where: str) -> _Ref | None:
        """The node a reference written in ``scope`` names (``12``, ``SUB:12``, ``SUB:alias``)."""
        match = _REF_RE.match(written)
        if match is None:
            self.error(
                "DECK_SUBMODEL_NODE", f"{self._where(scope)}: {where}: {written!r} is no node"
            )
            return None
        names = [name.strip() for name in match.group(1).split(":") if name.strip()]
        token = match.group(2)
        target = scope
        if names:
            found = _find_submodel(scope, names)
            if len(found) != 1:
                what = "no" if not found else "more than one"
                self.error(
                    "DECK_SUBMODEL_UNKNOWN",
                    f"{self._where(scope)}: {where}: {':'.join(names)} names {what} submodel of "
                    f"{scope.name}",
                )
                return None
            target = found[0]
        if token.isdigit():
            number: int | None = int(token)
        else:
            number = target.aliases.get(token)
            if number is None and target is scope:
                number = scope.integer_locals.get(token.upper())
        if number is None or number not in target.nodes:
            self.error(
                "DECK_SUBMODEL_NODE",
                f"{self._where(scope)}: {where}: {written.strip()} is no node of {target.label}",
            )
            return None
        key = (target, number)
        merged = False
        while key in self.merged:
            parent, holder = self.merged[key]
            if holder is not scope and scope.is_ancestor_of(holder):
                self.error(
                    "DECK_SUPERNODE_CONSTITUENT",
                    f"{self._where(scope)}: {where}: {written.strip()} is a constituent of "
                    f"supernode {parent[1]} of {holder.label}, which ESATAN-TMS does not let "
                    f"{scope.label} name",
                )
                return None
            key = parent
            merged = True
        return _Ref(key[0], key[1], merged)

    def _only_a_submodels(self, number: int) -> bool:
        """Whether a submodel's node, and none of the main model, has ``number``."""
        return number in self.placed and number not in self.main.nodes

    def _names_a_submodels_node(self, number: int, where: str) -> bool:
        """Report a node number of the main model's text that only a submodel's node has.

        In the joined model it would be taken for that node; ESATAN-TMS
        refuses it, for the main model names the nodes of its submodels
        through theirs.
        """
        if not self._only_a_submodels(number):
            return False
        model, own = self.placed[number]
        advice = f"which is written {model.label}:{own}"
        if where.upper() in self.main.defined:
            advice = "and ESATAN-TMS takes no constant or array called as an entity of a node"
        self.error(
            "DECK_SUBMODEL_NODE",
            f"main model: {where}: {number} is no node of the main model; the joined model has "
            f"it for node {own} of {model.label}, {advice}",
        )
        return True

    def _where(self, model: _Model) -> str:
        return "main model" if model is self.main else f"submodel {model.label}"

    def _node_text(self, scope: _Model, written: str, where: str) -> tuple[str, _Ref | None, bool]:
        """A node reference rewritten: (text, the node or None, whether it names another model)."""
        match = _REF_RE.match(written)
        qualified = bool(match and match.group(1).strip())
        if scope is self.main and not qualified:
            if match is not None and match.group(2).isdigit():
                number = int(match.group(2))
                if number in scope.nodes:
                    return written, _Ref(scope, number, False), False
                if self._names_a_submodels_node(number, where):
                    return str(self.no_node), None, True
            return written, None, False
        ref = self.resolve_node(scope, written, where)
        if ref is None:
            return written, None, qualified
        number = self.offsets[ref.model] + ref.number
        lead = written[: len(written) - len(written.lstrip())]
        trail = written[len(written.rstrip()) :]
        return f"{lead}{number}{trail}", ref, qualified

    # -- the scanner

    def rewrite(self, scope: _Model, text: str, *, operations: bool = False) -> str:
        """``text`` of ``scope`` with its references written for the joined model."""
        if not operations:
            return self._rewrite_code(scope, text)
        out = []
        as_it_is = False
        for lines in _statements(text):
            if scope is self.main and _FORTRAN_ROUTINE_RE.match(" ".join(lines)):
                as_it_is = True
            out.append("\n".join(lines) if as_it_is else self._rewrite_statement(scope, lines))
            as_it_is = as_it_is and _ROUTINE_END_RE.match(lines[0]) is None
        return "\n".join(out)

    def _rewrite_statement(self, scope: _Model, lines: list[str]) -> str:
        """A statement of an operations block, on as many lines as it has."""
        if _FORMAT_RE.match(lines[0]):  # Its T10 and A10 are a column and a width.
            return "\n".join(lines)
        if len(lines) == 1:
            line = lines[0]
            if is_fortran_comment_line(line):
                return line
            return self._rewrite_code(scope, line, operations=True)
        parts = _joined(lines)
        ends = list(accumulate(len(part) for part in parts))[:-1]
        text = self._rewrite_code(scope, "".join(parts), operations=True, breaks=ends)
        first, *others = text.split("\n")
        heads = (_continuation(line)[0] for line in lines[1:])
        return "\n".join(
            [first, *(f"{head}{part}" for head, part in zip(heads, others, strict=True))]
        )

    def _rewrite_code(
        self, scope: _Model, text: str, *, operations: bool = False, breaks: Sequence[int] = ()
    ) -> str:
        """``text`` rewritten, with a line break where ``breaks`` says one was.

        A name or a reference that goes on from one line to the next is written
        whole on the line it starts in.
        """
        if (
            scope is self.main
            and ":" not in text
            and not breaks
            and not any(map(self._only_a_submodels, map(int, _DIGITS_RE.findall(text))))
        ):
            return text
        out: list[str] = []
        pending = list(breaks)
        position = 0

        def as_written(end: int) -> None:
            start = position
            while pending and pending[0] <= end:
                stop = max(start, pending.pop(0))
                out.append(f"{text[start:stop]}\n")
                start = stop
            out.append(text[start:end])

        while True:
            match = _SCAN_RE.search(text, position)
            if match is None:
                as_written(len(text))
                return "".join(out)
            as_written(match.start())
            position = match.start()
            if match.group("skip") is not None:
                as_written(match.end())
                position = match.end()
                continue
            position = match.end()
            if match.group("cond") is not None:
                replaced, end = self._conductor_reference(scope, text, match, operations)
                out.append(replaced)
                position = end
            elif match.group("chain") is not None:
                out.append(self._chain(scope, match.group("chain")))
            elif match.group("entity") is not None:
                out.append(self._entity(scope, match))
            else:
                subscripted = text[position:].lstrip().startswith("(")
                local = operations and not subscripted
                out.append(self._name(scope, match.group("name"), local=local))

    def _conductor_reference(
        self, scope: _Model, text: str, match: re.Match[str], operations: bool
    ) -> tuple[str, int]:
        open_at = match.end() - 1
        close = _matching_parenthesis(text, open_at)
        if close < 0:
            return match.group(0), match.end()
        args = _split_top_level(text[open_at + 1 : close], ",")
        if len(args) < 2 or not all(_REF_RE.match(arg) for arg in args[:2]):
            return match.group(0), match.end()
        if operations and any(_is_variable(scope, arg.strip()) for arg in args[:2]):
            return match.group(0), match.end()  # The block's reader says what it takes.
        where_model = scope
        if match.group("ccname"):
            names = [name.strip() for name in match.group("ccname").split(":")]
            found = _find_submodel(scope, names)
            if len(found) != 1:
                self.error(
                    "DECK_SUBMODEL_UNKNOWN",
                    f"{self._where(scope)}: {match.group(0).strip()} names no single submodel",
                )
                return match.group(0), match.end()
            where_model = found[0]
        kind = match.group("kind").upper()
        written = [self._node_text(where_model, arg, kind)[0] for arg in args[:2]]
        rest = [self.rewrite(scope, arg) for arg in args[2:]]
        return f"{kind}({', '.join(part.strip() for part in (*written, *rest))})", close + 1

    def _chain(self, scope: _Model, chain: str) -> str:
        parts = [part.strip() for part in chain.split(":")]
        first = parts[0].upper()
        if first in _ENTITY_SET and len(parts) > 1 and parts[-1].upper() not in _BLOCK_NAMES:
            entity = self._entity_chain(scope, parts)
            if entity is not None:
                return entity
        if _find_submodel(scope, parts) or parts[-1].upper() in _BLOCK_NAMES:
            # A submodel designator passed to a library routine, or a call of a
            # submodel's operations block: no entity to rename.
            return chain
        names, last = parts[:-1], parts[-1]
        found = [] if last.isdigit() else _find_submodel(scope, names)
        if len(found) != 1:
            what = "more than one submodel" if found else f"no submodel of {scope.name}"
            self.error("DECK_SUBMODEL_UNKNOWN", f"{self._where(scope)}: {chain} names {what}")
            return chain
        mangled = self.joined_name(found[0], last)
        if mangled is None:
            self.error(
                "DECK_SUBMODEL_NAME",
                f"{self._where(scope)}: {chain}: {found[0].label} defines no constant, array, "
                f"local or routine named {last}",
            )
        return mangled or chain

    def joined_name(self, model: _Model, name: str) -> str | None:
        """The joined model's name of what ``model`` defines as ``name``; None for nothing.

        Of two names that differ only in case each keeps its own, for the
        reader to tell them apart, or to say that it cannot.
        """
        mangled = self.mangled.get((model, name.upper()))
        if mangled is None or name not in model.respelled:
            return mangled
        start = 0 if model is self.main else len(_SEPARATOR.join((*model.path, "")))
        return mangled[:start] + name + mangled[start + len(name) :]

    def _entity_chain(self, scope: _Model, parts: list[str]) -> str | None:
        rest = parts[1:]
        names, token = rest[:-1], rest[-1]
        if names and len(_find_submodel(scope, names)) != 1:
            return None
        target = _find_submodel(scope, names)[0] if names else scope
        if not token.isdigit() and token not in target.aliases:
            return None
        written = ":".join(rest)
        text, ref, _ = self._node_text(scope, written, parts[0])
        if ref is None and scope is self.main and not names:
            return f"{parts[0]}:{token}"
        return f"{parts[0]}{text}"

    def _entity(self, scope: _Model, match: re.Match[str]) -> str:
        if scope is self.main:
            if self._names_a_submodels_node(int(match.group("number")), match.group(0)):
                # As a name without a value: what reads it is left out too.
                return f"{match.group('ename')}{self.no_node}"
            return match.group(0)
        ref = self.resolve_node(scope, match.group("number"), match.group(0))
        if ref is None:
            return f"{match.group('ename')}{self.offsets[scope] + int(match.group('number'))}"
        return f"{match.group('ename')}{self.offsets[ref.model] + ref.number}"

    def _name(self, scope: _Model, name: str, *, local: bool = False) -> str:
        """A name of ``scope`` for the joined model.

        ``local``: as a variable of an operations block, which ``scope`` need
        not define.  One called as something of another model gets a name of
        its own, with the same first letter, for that gives it its type.
        """
        if scope is self.main:
            return name
        upper = name.upper()
        if upper in scope.defined or upper in scope.routines:
            return self.joined_name(scope, name) or name
        if upper in _RESERVED or upper not in self.foreign:
            return name
        if local or upper in scope.declared:
            return _SEPARATOR.join((name, *scope.path))
        self.error(
            "DECK_SUBMODEL_NAME",
            f"submodel {scope.label}: {name} is not defined there (a submodel sees only its own "
            "names and those of its submodels, through their concatenated names)",
        )
        return _SEPARATOR.join((*scope.path, name))

    # -- blocks

    def nodes_text(self, scope: _Model, text: str) -> str:
        """``$NODES`` of ``scope``: numbers moved, supernode sums and constituents removed."""
        out: list[str] = []
        unit = self._unit(scope)
        for definition in _split_top_level(text, ";"):
            head = _NODE_HEAD_RE.match(definition)
            if head is None:
                if definition.strip():
                    out.append(self.rewrite(scope, definition))
                continue
            number = int(head.group(4))
            if (scope, number) in self.merged:
                continue
            rest = definition[head.end() :]
            label = _LABEL_RE.match(rest)
            label_text = label.group(0) if label is not None else ""
            if label is not None:
                rest = rest[label.end() :]
            total = _SUPERNODE_SUM_RE.match(rest)
            if total is not None:
                rest = rest[total.end() :]
            rest = self.rewrite(scope, rest)
            if unit is not None:
                rest = self._with_unit(scope, number, rest, unit)
            new_number = self.offsets[scope] + number
            out.append(f"{head.group(1)}{head.group(2)}{new_number}{label_text}{rest}")
        return ";".join(out) + (";" if out and not out[-1].strip().endswith(";") else "")

    def _unit(self, scope: _Model) -> str | None:
        """The unit a submodel's literal temperatures are in, when not the main model's.

        A submodel's own ``TEMP = unit``, or Celsius: ESATAN-TMS does not pass
        the unit of the model that holds it down to it.
        """
        if scope is self.main:
            return None
        unit = _temperature_unit(scope.options) or "C"
        return unit if unit != self.main_unit else None

    def _with_unit(self, scope: _Model, number: int, rest: str, unit: str) -> str:
        items = _split_top_level(rest, ",")
        for index, item in enumerate(items[1:], start=1):
            named = re.match(rf"^(\s*)({_NAME})(\s*=\s*)(.*?)(\s*)$", item, re.DOTALL)
            if named is None and index == 1:
                value, before, after = item.strip(), item[: len(item) - len(item.lstrip())], ""
                after = item[len(item.rstrip()) :]
            elif named is not None and named.group(2).upper() == "T":
                value = named.group(4)
                before = named.group(1) + named.group(2) + named.group(3)
                after = named.group(5)
            else:
                continue
            if "[" in value:
                return rest
            if _REAL_LITERAL_RE.match(value):
                items[index] = f"{before}{value.strip()}[{unit}]{after}"
                return ",".join(items)
            self.warning(
                "DECK_TEMP_OPTION_EXPRESSION",
                f"submodel {scope.label}: TEMP = {unit}: the temperature of node {number} is an "
                "expression; it is read in the main model's unit",
            )
            return rest
        return rest

    def conductors_text(self, scope: _Model, text: str) -> str:
        out: list[str] = []
        for definition in _split_top_level(text, ";"):
            head = _CONDUCTOR_HEAD_RE.match(definition)
            close = _matching_parenthesis(definition, head.end() - 1) if head else -1
            args = (
                _split_top_level(definition[head.end() : close], ",") if head and close > 0 else []
            )
            if head is None or len(args) != 2 or not all(_REF_RE.match(arg) for arg in args):
                if definition.strip():
                    out.append(self.rewrite(scope, definition))
                continue
            kind = head.group(1).upper()
            pair = [self._node_text(scope, arg, f"{kind}({','.join(args)})") for arg in args]
            if any(text_ref[1] is None and text_ref[2] for text_ref in pair) or (
                scope is not self.main and any(text_ref[1] is None for text_ref in pair)
            ):
                continue
            if kind == "GV" and any(qualified for _, _, qualified in pair):
                self.error(
                    "DECK_SUBMODEL_GV",
                    f"{self._where(scope)}: GV({', '.join(a.strip() for a in args)}) joins two "
                    "models; ESATAN-TMS defines no view factor between submodels; skipped",
                )
                continue
            first, second = pair[0][1], pair[1][1]
            if (
                first is not None
                and second is not None
                and (first.merged or second.merged)
                and self.global_number(first.model, first.number)
                == self.global_number(second.model, second.number)
            ):
                self.internal_dropped += 1
                continue
            self._note_conductor(scope, kind, first, second)
            value = self.rewrite(scope, definition[close + 1 :])
            out.append(f"\n{kind}({pair[0][0].strip()}, {pair[1][0].strip()}){value}")
        return ";".join(out) + (";" if out else "")

    def _note_conductor(
        self, scope: _Model, kind: str, first: _Ref | None, second: _Ref | None
    ) -> None:
        """Keep the model that defines a conductor, where its nodes do not tell it."""
        if first is None or second is None:  # Aliases of the main model's nodes.
            return
        ends = sorted(self.global_number(end.model, end.number) for end in (first, second))
        pair, path = (kind, ends[0], ends[1]), ":".join(scope.path)
        self.conductor_scopes.setdefault(pair, []).append(path)
        if all(end.model is scope and not end.merged for end in (first, second)):
            return
        self.conductor_models[pair] = path

    def alias_text(self, scope: _Model, text: str) -> str:
        out: list[str] = []
        for definition in _split_top_level(text, ";"):
            match = _ALIAS_RE.match(definition)
            if match is None:
                if definition.strip():
                    out.append(definition)
                continue
            name = self.alias_mangled[scope, match.group(1)]
            number = self.global_number(scope, int(match.group(3)))
            out.append(f"\n{name} = {match.group(2)}{number}")
        return ";".join(out) + (";" if out else "")

    def data_text(self, scope: _Model, block: _Block) -> str:
        """A ``$LOCALS``, ``$CONSTANTS`` or ``$ARRAYS`` block of ``scope``, rewritten."""
        skipped: list[str] = []
        text = strip_data_comments(block.text, skipped)
        self.report_skipped(skipped)
        out: list[str] = []
        for header, section in _sections(text):
            kind = _header_type(header)
            if kind == "CONTROL" and scope is not self.main:
                if section.strip():
                    self.warning(
                        "DECK_SUBMODEL_CONTROL",
                        f"submodel {scope.label}: its $CONTROL constants are not applied; the "
                        "main model's hold for the whole model",
                    )
                continue
            if kind == "TABLE" and scope is not self.main:
                out.append(f"{header}{self._table_names(scope, section)}")
            else:
                out.append(f"{header}{self.rewrite(scope, section)}")
        return "".join(out)

    def _table_names(self, scope: _Model, section: str) -> str:
        definitions = _split_top_level(section, ";")
        for index, definition in enumerate(definitions):
            match = re.match(rf"^(\s*)({_NAME})", definition)
            if match is not None and match.group(2).upper() in scope.defined:
                mangled = self.joined_name(scope, match.group(2)) or match.group(2)
                definitions[index] = match.group(1) + mangled + definition[match.end() :]
        return ";".join(definitions)

    def report_skipped(self, skipped: list[str]) -> None:
        """Report the Fortran comment lines skipped in a data block, as the reader does."""
        for line in skipped:
            self.warning(
                "DECK_COLUMN1_COMMENT",
                f"{line.strip()[:40]!r}: only '#' starts a comment in an ESATAN-TMS data "
                "block; the line is skipped as a Fortran comment",
            )

    @staticmethod
    def has_statements(text: str) -> bool:
        """Whether an operations block holds anything but comments."""
        for line in text.split("\n"):
            if is_fortran_comment_line(line):
                continue
            hash_at = line.find("#")
            if (line[:hash_at] if hash_at >= 0 else line).strip():
                return True
        return False


# ------------------------------------------------------------- the writer


def _last(model: _Model, keyword: str) -> _Block | None:
    found = [block for block in model.blocks if block.keyword == keyword]
    return found[-1] if found else None


def _locals_parts(text: str) -> tuple[str, str]:
    """A ``$LOCALS`` text as (the definitions before any type header, the rest).

    Each part starts and ends on a line of its own, so the parts of several
    models can be joined (the untyped ones first: they are read before the
    first type header).
    """
    match = _TYPE_HEADER_RE.search(text)
    untyped, typed = (text, "") if match is None else (text[: match.start()], text[match.start() :])
    return (f"\n{untyped}\n" if untyped.strip() else ""), (f"\n{typed}\n" if typed.strip() else "")


class _Writer:
    """Writes the joined model: the main model's blocks with what the submodels add."""

    def __init__(self, joiner: _Joiner) -> None:
        self.joiner = joiner
        self.main = joiner.main
        # What the submodels add to the main model's blocks, as text.
        self.added: dict[str, list[str]] = {"$NODES": [], "$ALIAS": [], "$CONDUCTORS": []}
        self.locals_untyped: list[str] = []
        self.locals_typed: list[str] = []
        self.data_blocks: list[tuple[str, str]] = []
        self.operations: dict[str, list[str]] = {
            keyword: [] for keyword in (*_JOINED_OPERATIONS, "$EVENTS")
        }
        self.others: list[tuple[str, str]] = []
        self.out: list[str] = []

    # -- what the submodels add

    def collect(self) -> None:
        for model in self.main.walk():
            if model is not self.main:
                self._collect_network(model, "$NODES", self.joiner.nodes_text)
                self._collect_network(model, "$ALIAS", self.joiner.alias_text)
                self._collect_locals(model)
                self._collect_blocks(model)
        places = {model: i for i, model in enumerate(self.main.walk())}
        for model in self.main.post_order():
            if model is self.main:
                continue
            # ESATAN-TMS numbers the conductors of a pair in file order, and a
            # submodel is written before the conductors of the model that holds it.
            self._collect_network(model, "$CONDUCTORS", self.joiner.conductors_text)
            for keyword, parts in self.operations.items():
                blocks = [block for block in model.blocks if block.keyword == keyword]
                if not blocks:
                    continue
                parts.append(
                    f"# {model.label}" if keyword == "$EVENTS" else _PART_MARK.format(places[model])
                )
                for block in blocks:
                    text = self.joiner.rewrite(model, block.text, operations=True)
                    parts.append(_typed_functions(text) if keyword == "$SUBROUTINES" else text)

    def _collect_network(
        self, model: _Model, keyword: str, writer: Callable[[_Model, str], str]
    ) -> None:
        block = _last(model, keyword)
        if block is not None:
            text = self._stripped(block)
            self.added[keyword].append(f"# {model.label}\n{writer(model, text)}")

    def _collect_locals(self, model: _Model) -> None:
        block = _last(model, "$LOCALS")
        if block is not None:
            untyped, typed = _locals_parts(self.joiner.data_text(model, block))
            self.locals_untyped.append(untyped)
            self.locals_typed.append(typed)
        keywords = [block.keyword for block in model.blocks]
        nodes_at = keywords.index("$NODES") if "$NODES" in keywords else len(keywords)
        for keyword in ("$ALIAS", "$CONDUCTORS"):
            if keyword in keywords and keywords.index(keyword) < nodes_at:
                self.joiner.error(
                    "DECK_BLOCK_ORDER",
                    f"submodel {model.label}: {keyword} comes before $NODES, which ESATAN-TMS "
                    "refuses; both are read",
                )

    def _collect_blocks(self, model: _Model) -> None:
        for block in model.blocks:
            if block.keyword in ("$CONSTANTS", "$ARRAYS"):
                self.data_blocks.append((block.line, self.joiner.data_text(model, block)))
            elif block.keyword in _MAIN_ONLY and self.joiner.has_statements(block.text):
                self.joiner.info(
                    "DECK_SUBMODEL_BLOCK_IGNORED",
                    f"submodel {model.label}: {block.keyword} is read in the main model only; "
                    "ignored, as ESATAN-TMS ignores it",
                )
            elif block.keyword not in (*_OPERATIONS, "$LOCALS", *self.added):
                self.others.append((block.line, block.text))

    def _stripped(self, block: _Block) -> str:
        skipped: list[str] = []
        text = strip_data_comments(block.text, skipped)
        self.joiner.report_skipped(skipped)
        return text

    # -- the text

    def write(self, preamble: list[str], trailing: list[str]) -> str:
        main = self.main
        options = f", {main.options}" if main.options else ""
        self.out = [*preamble, f"$MODEL {main.name}{options}", *main.title]
        keywords = [block.keyword for block in main.blocks]
        for keyword in ("$LOCALS", "$NODES"):
            if keyword not in keywords:
                self._insert(keyword)
        last_nodes = max((i for i, k in enumerate(keywords) if k == "$NODES"), default=-1)
        last_data = max((i for i, k in enumerate(keywords) if k not in _OPERATIONS), default=-1)
        if last_nodes < 0:
            self._after_nodes(keywords)
        if last_data < 0:
            self._after_data()
        last_of = {keyword: index for index, keyword in enumerate(keywords)}
        first_of = {keyword: keywords.index(keyword) for keyword in keywords}
        for index, block in enumerate(main.blocks):
            text = self._main_block(
                block, first=first_of[block.keyword] == index, last=last_of[block.keyword] == index
            )
            self.out.extend([block.line, text])
            if index == last_nodes:
                self._after_nodes(keywords)
            if index == last_data:
                self._after_data()
        for keyword in self.operations:
            if keyword not in keywords:
                self._insert(keyword)
        for line, text in self.others:
            self.out.extend([line, text])
        self.out.extend([main.end_text, *trailing])
        return "\n".join(self.out)

    def _main_block(self, block: _Block, *, first: bool, last: bool) -> str:
        """A block of the main model, with what the submodels add to it."""
        if block.keyword in ("$LOCALS", "$NODES", "$ALIAS", "$CONDUCTORS"):
            return self._main_network(block, last=last)
        if block.keyword in ("$CONSTANTS", "$ARRAYS"):
            return self.joiner.data_text(self.main, block)
        if block.keyword not in _OPERATIONS:
            return block.text
        text = self.joiner.rewrite(self.main, block.text, operations=True)
        joined = self.operations.get(block.keyword)
        if not joined or not first:
            return text
        # The submodels' blocks run before the main model's, as in ESATAN-TMS.
        mark = "" if block.keyword == "$EVENTS" else _PART_MARK.format(0) + "\n"
        return "\n".join(joined) + "\n" + mark + text

    def _main_network(self, block: _Block, *, last: bool) -> str:
        """A ``$LOCALS``, ``$NODES``, ``$ALIAS`` or ``$CONDUCTORS`` of the main model."""
        keyword = block.keyword
        text = self._stripped(block)
        if keyword == "$NODES":
            text = self.joiner.nodes_text(self.main, text)
        elif keyword == "$CONDUCTORS":
            text = self.joiner.conductors_text(self.main, text)
        elif keyword == "$LOCALS":
            text = self.joiner.data_text(self.main, _Block(keyword, block.line, text.split("\n")))
        if not last:
            # ESATAN-TMS reads the last one; the submodels' data go there.
            return text
        if keyword == "$LOCALS":
            untyped, typed = _locals_parts(text)
            return untyped + "".join(self.locals_untyped) + typed + "".join(self.locals_typed)
        if not self.added.get(keyword):
            return text
        parts = [text, *self.added[keyword]]
        if keyword == "$CONDUCTORS":
            parts = [*self.added[keyword], f"# {self.main.label}\n{text}"]
        return "\n".join(parts)

    def _insert(self, keyword: str) -> None:
        """A block the main model lacks, holding only what the submodels add."""
        if keyword == "$LOCALS":
            body = "".join(self.locals_untyped) + "".join(self.locals_typed)
        elif keyword in self.added:
            body = "\n".join(self.added[keyword])
        else:
            body = "\n".join(self.operations[keyword])
        if body.strip():
            self.out.extend([keyword, body])

    def _after_nodes(self, keywords: list[str]) -> None:
        for keyword in ("$ALIAS", "$CONDUCTORS"):
            if keyword not in keywords:
                self._insert(keyword)

    def _after_data(self) -> None:
        for line, text in self.data_blocks:
            self.out.extend([line, text])


def _is_variable(scope: _Model, written: str) -> bool:
    """Whether a node reference of an operations block is a variable: no number, no known name."""
    known = written in scope.aliases or written.upper() in scope.integer_locals
    return written.isidentifier() and not known


def _typed_functions(text: str) -> str:
    """A submodel's rewritten routines, each function with its type written.

    Without one it has the implicit type of its name in the deck, which the
    name it has in the joined model no longer shows.
    """

    def typed(match: re.Match[str]) -> str:
        name = match.group(3).rpartition(_SEPARATOR)[2]
        ftype = "INTEGER" if name[0].upper() in "IJKLMN" else "DOUBLE PRECISION"
        return f"{match.group(1)}{ftype} {match.group(2)}"

    return "\n".join(_UNTYPED_FUNCTION_RE.sub(typed, line) for line in text.split("\n"))


def calling_order(submodels: Iterable[str]) -> list[str]:
    """The submodels of :attr:`Flattened.submodels` in the order ESATAN-TMS calls their blocks.

    Each after those it holds: ``MID:LEAF``, ``MID``, ``ARM``.
    """
    order: list[str] = []
    above: list[str] = []
    for submodel in submodels:  # Each comes before those it holds.
        while above and not submodel.startswith(f"{above[-1]}:"):
            order.append(above.pop())
        above.append(submodel)
    return [*order, *reversed(above)]


def split_operations(text: str) -> list[tuple[int, int, str]]:
    """The operations each model has in a block of the joined text, in the order they run.

    ``(model, first line, text)``: ``model`` is the submodel's place in
    :attr:`Flattened.submodels` counted from 1, 0 for the main model; the
    line is that of ``text`` in the block.
    """
    marks = list(_PART_RE.finditer(text))
    if not marks:
        return [(0, 1, text)]
    ends = [mark.start() for mark in marks[1:]] + [len(text)]
    return [
        (int(mark.group(1)), text.count("\n", 0, mark.end()) + 2, text[mark.end() + 1 : end])
        for mark, end in zip(marks, ends, strict=True)
    ]


def _report_options(joiner: _Joiner) -> None:
    for model in joiner.main.walk():
        if model is joiner.main:
            continue
        written = model.options if model.copy_options is None else model.copy_options
        given = _temperature_unit(written)
        unit = _temperature_unit(model.options) or "C"
        if given is not None and given != unit:
            joiner.warning(
                "DECK_MODEL_OPTION",
                f"$MODEL {model.name}: TEMP = {given} is not applied, as in ESATAN-TMS: the "
                f"temperatures are in the unit of the model that $REPEAT copies, {unit}",
            )
        others = [
            option.strip()
            for option in _split_top_level(written, ",")
            if option.strip() and not _TEMP_RE.match(option)
        ]
        if others:
            joiner.warning(
                "DECK_MODEL_OPTION",
                f"$MODEL {model.name}: options {', '.join(others)!r} are not applied",
            )


def _report_end_names(joiner: _Joiner) -> None:
    for model in joiner.main.walk():
        if model is joiner.main:
            continue
        keyword = _keyword_line(model.end_text)
        name = keyword[1].strip() if keyword is not None else ""
        if name and name.upper() != model.name.upper():
            joiner.warning(
                "DECK_ENDMODEL_NAME",
                f"$ENDMODEL {name} does not name the submodel, {model.name}",
            )


def flatten(text: str, *, numbering: Numbering = "auto") -> Flattened:
    """Write an analysis file that holds submodels as one model.

    ``text`` is the whole file (its ``$INCLUDE`` files read in).  Raises
    :class:`~pycanha.io.esatan.errors.EsatanParseError` for a file whose model
    tree cannot be read; what else ESATAN-TMS refuses is in
    :attr:`Flattened.messages`.  See the module's description.
    """
    preamble, main, trailing = _TreeReader().read(text)
    _set_paths(main)
    _expand_repeats(main)
    _set_paths(main)
    joiner = _Joiner(main, numbering)
    joiner.analyse()
    _report_options(joiner)
    _report_end_names(joiner)
    joiner.merge_supernodes()
    joiner.number()
    writer = _Writer(joiner)
    writer.collect()
    flat = writer.write(preamble, trailing)
    if joiner.internal_dropped:
        joiner.info(
            "DECK_SUPERNODE_INTERNAL",
            f"{joiner.internal_dropped} conductors join two constituents of one supernode; "
            "dropped, as ESATAN-TMS drops them",
        )
    node_numbers: dict[str, int] = {}
    supernodes: dict[int, list[str]] = {}
    for model in main.walk():
        for number in model.nodes:
            if model is not main:
                node_numbers[f"{model.label}:{number}"] = joiner.global_number(model, number)
            if (model, number) in joiner.merged and model is not main:
                supernode = joiner.global_number(model, number)
                supernodes.setdefault(supernode, []).append(f"{model.label}:{number}")
    names = {
        f"{model.label}:{model.defined.get(upper, upper)}": mangled
        for (model, upper), mangled in joiner.mangled.items()
        if model is not main
    }
    names.update(
        (f"{model.label}:{name}", joiner.joined_name(model, name) or name)
        for model in main.walk()
        if model is not main
        for name in model.respelled
    )
    names.update(
        {
            f"{model.label}:{alias}": mangled
            for (model, alias), mangled in joiner.alias_mangled.items()
        }
    )
    core_names = _core_names(main)
    placements, flat_labels, core_labels = _placements(joiner, core_names)
    return Flattened(
        text=flat,
        submodels=tuple(model.label for model in main.walk() if model is not main),
        node_numbers=node_numbers,
        supernodes={number: tuple(parts) for number, parts in supernodes.items()},
        names=names,
        offsets={
            model.label: offset for model, offset in joiner.offsets.items() if model is not main
        },
        messages=tuple(joiner.messages),
        core_names=core_names,
        placements=placements,
        flat_labels=flat_labels,
        core_labels=core_labels,
        conductor_models=joiner.conductor_models,
        shared_conductors={
            pair: models for pair, models in joiner.conductor_scopes.items() if len(set(models)) > 1
        },
    )


def _core_names(main: _Model) -> dict[str, str]:
    """Each submodel's pycanha-core name: its concatenated name joined by ``__``, lower case."""
    names: dict[str, str] = {}
    taken: dict[str, str] = {}
    for model in main.walk():
        if model is main:
            continue
        name = _SEPARATOR.join(model.path).lower()
        if name == "root" or name in taken:
            other = "pycanha-core's ROOT" if name == "root" else f"submodel {taken[name]}"
            msg = (
                f"submodel {model.label} would be the pycanha-core submodel {name!r}, which is "
                f"{other}'s name"
            )
            raise EsatanParseError(msg)
        taken[name] = model.label
        names[model.label] = name
    return names


def _placements(
    joiner: _Joiner, core_names: dict[str, str]
) -> tuple[tuple[tuple[str, int, int], ...], dict[int, str], dict[str, str]]:
    """Where every submodel node goes in pycanha-core's submodels (see :class:`Flattened`)."""
    main = joiner.main
    placements: list[tuple[str, int, int]] = []
    flat_labels: dict[int, str] = {}
    core_labels: dict[str, str] = {}
    for model in main.walk():
        for number in model.nodes:
            key: tuple[_Model, int] = (model, number)
            while key in joiner.merged:
                key = joiner.merged[key][0]
            home, home_number = key
            label = str(home_number) if home is main else f"{core_names[home.label]}:{home_number}"
            if model is main:
                continue
            core_labels[f"{model.label}:{number}"] = label
            if (model, number) not in joiner.merged:
                flat = joiner.offsets[model] + number
                placements.append((model.label, number, flat))
                flat_labels[flat] = label
    return tuple(placements), flat_labels, core_labels


_CORE_ENTITY_RE = re.compile(
    rf"(?P<skip>'(?:[^']|'')*'?|\"[^\"\n]*\"?|#[^\n]*)"
    rf"|(?<![\w.:])(?P<ename>{'|'.join(_ENTITIES)})(?P<number>\d+)(?![\w.])"
    rf"|(?P<kind>(?<![\w.:])(?:GL|GR|GF))\s*\(\s*(?P<n1>\d+)\s*,\s*(?P<n2>\d+)\s*(?P<rest>[,)])",
    re.IGNORECASE,
)


def core_syntax(text: str, flat_labels: Mapping[int, str]) -> str:
    """An operations block of the one-model text with its submodel nodes written for pycanha-core.

    ``T101`` -> ``T:panel:1``, ``GL(101, 5)`` -> ``GL(panel:1, 5)``, for the
    numbers ``flat_labels`` gives; every other number is left as it is (a node
    number passed to a routine as a plain integer is not one this can tell).
    Fortran comment lines, ``#`` comments and strings are left alone.
    """
    if not flat_labels:
        return text

    def node(number: str) -> str:
        return flat_labels.get(int(number), number)

    def replace(match: re.Match[str]) -> str:
        if match.group("skip") is not None:
            return match.group(0)
        if match.group("ename") is not None:
            label = flat_labels.get(int(match.group("number")))
            return match.group(0) if label is None else f"{match.group('ename')}:{label}"
        kind, rest = match.group("kind"), match.group("rest")
        return f"{kind}({node(match.group('n1'))}, {node(match.group('n2'))}{rest}"

    return "\n".join(
        line if is_fortran_comment_line(line) else _CORE_ENTITY_RE.sub(replace, line)
        for line in text.split("\n")
    )
