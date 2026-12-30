"""From an ESATAN analysis file (``.d``) to its results, in one call.

:func:`run` reads the file, runs its operations blocks around pycanha's
solvers as ESATAN does, and saves what the deck solves::

    from pycanha.io.esatan import run

    result = run("heater_plate.d")
    result.solutions["transient"].T.values  # kelvin, a row per output time

Everything the deck asks for that pycanha does not do is looked for before
anything is solved.  If there is any, nothing is solved: the
:class:`DeckNotSupportedError` lists all of it, with the names to pass as
``allow`` to go on without those statements.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pycanha_core as pcc

from pycanha import ThermalModel, log
from pycanha.tmm import keys as node_keys

from ..diagnostics import Severity
from ..esatan_reader import ESATANReader
from ..results import save_results
from .attributes import ESATAN_NODE_ATTRS
from .errors import EsatanParseError
from .fortran import FortranError
from .lang.diagnostics import DiagnosticCollector
from .ops import (
    Interpreter,
    Library,
    OpsError,
    OpsRun,
    OpsRuntimeError,
    OpsStop,
    OpsUnsupportedError,
    Output,
    Param,
    Routine,
    ThermalModelView,
    default_library,
    ir,
    logical_lines,
    parse_block,
)
from .ops.data_blocks import DataBlockFormulas, DerivedConstant
from .ops.entities import CONTROL_CONSTANTS, CONTROL_DEFAULTS
from .ops.ftypes import FType
from .ops.heaters import DEFINITIONS
from .ops.preflight import changed_names, changed_places, check, reached_routines, read_places
from .ops.storage import FArray, Table
from .ops.subroutines import UserRoutine, define, parse_subroutines
from .statement_translator import code_lines
from .submodels import calling_order, split_operations

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from .arrays import DeckArray
    from .ops.entities import Place
    from .ops.ftypes import Value

__all__ = ["DeckNotSupportedError", "DeckProblem", "DeckRun", "run"]

#: The blocks ESATAN runs, in the order they first run.
_BLOCKS = ("$INITIAL", "$EXECUTION", "$VARIABLES1", "$VARIABLES2", "$OUTPUTS")
#: The numeric control constants that a solution sets as it goes.
_SET_BY_THE_RUN = ("TIMEO", "TIMEN", "TIMEM", "DTIMEU", "LOOPCT", "STEPCT")
_ARRAY_TYPES = {"REAL": FType.DOUBLE, "INTEGER": FType.INTEGER, "CHARACTER": FType.CHARACTER}
#: The control constants the run or a library routine reads.
_CONTROLS_USED = frozenset(
    {
        *("ARITH", "DAMPT", "DTIMEI", "DTMAX", "DTMIN", "DTPMAX", "DTROCA", "FORMAT", "METHOD"),
        *("NLOOP", "OUTIME", "OUTINT", "PABS", "RELXCA", "STEFAN", "TABS", "TIMEND", "TIMEO"),
    }
)
#: Those the blocks may set for themselves: times and counters, and texts of the reports.
_CONTROLS_TOLD = frozenset(
    {
        *("DTIMEU", "HEADER", "LOOPCT", "MODULE", "OPBLOK", "SOLTYP", "SOLVER", "STEPCT"),
        *("TFORM", "TFORMF", "THEAD", "TIMEM", "TIMEN"),
    }
)
#: ESATAN's name of each kind of solution (``SOLVER``) and ours.
_KINDS = {"SSTH": "steady", "TRTH": "transient"}
#: The codes of a literal of another type than the routine takes.
_MISMATCHES = frozenset({"DECK_UNSUPPORTED_ARGUMENT", "OPS_UNSUPPORTED_ARGUMENT"})
_NO_EVENTS = "$EVENTS: pycanha runs no event-based solution"
#: How to go on with a value of another type than a routine takes.
_CONVERT = "argument_mismatch='convert'"
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STRING_RE = re.compile(r"'[^']*'")
#: How many places the error shows for one problem.
_MOST_PLACES = 5


@dataclass(frozen=True)
class DeckProblem:
    """Something in a deck that :func:`run` does not solve with.

    ``allow`` is the name that makes :func:`run` go on without it, ``None``
    when nothing does and the deck has to be changed.  ``where`` is the block
    and the line in it, counted from the block's keyword.
    """

    message: str
    allow: str | None = None
    where: str = ""
    statement: str = ""


class DeckNotSupportedError(EsatanParseError):
    """A deck holds what pycanha cannot run; ``problems`` lists all of it."""

    def __init__(self, deck: Path, problems: Sequence[DeckProblem]) -> None:
        self.problems = tuple(problems)
        super().__init__(_problems_text(deck, self.problems))


@dataclass(frozen=True)
class DeckRun:
    """What :func:`run` solved and where it is.

    ``solutions`` holds one pycanha ``DataModel`` per solution of the deck, in
    the order they were solved: ``"steady"``, ``"transient"``, and
    ``"transient_2"`` for a second one that starts its time again.  Each has a
    row per output time, temperatures in kelvin.  They are also in ``model``
    (``model.tmm.thermal_data.models``), which is left as the run ended.
    """

    model: ThermalModel
    solutions: dict[str, pcc.tmm.DataModel]
    diagnostics: DiagnosticCollector
    directory: Path
    results_file: Path
    csv_files: tuple[Path, ...]

    def __repr__(self) -> str:
        lines = [self.diagnostics.headline()]
        lines += [f"  {name}: {_times_text(data)}" for name, data in self.solutions.items()]
        lines.append(f"  results in {self.directory}")
        return "\n".join(lines)


def _times_text(solution: pcc.tmm.DataModel) -> str:
    saved = [getattr(solution, attribute.name) for attribute in solution.populated_attributes]
    if not saved:
        return "no entity saved"
    times = saved[0].times
    if len(times) == 1:
        return f"1 output time, {times[0]:g} s"
    return f"{len(times)} output times, {times[0]:g} to {times[-1]:g} s"


def run(
    deck: str | Path,
    directory: str | Path | None = None,
    *,
    allow: Collection[str] = (),
    entities: Sequence[str] = ("T", "QS", "QA", "QE", "QI", "QR"),
    csv: Sequence[str] = ("T",),
    iteration: Literal["direct", "esatan"] = "direct",
    argument_mismatch: Literal["refuse", "convert"] = "refuse",
    temperature_units: Literal["auto", "C", "K"] | float = "auto",
    relocate_includes: bool = False,
) -> DeckRun:
    """Solve an ESATAN analysis file and save its results.

    The deck decides what is solved: its ``$EXECUTION`` block runs as in
    ESATAN-TMS, with ``SOLVFM`` on pycanha's steady solver and ``SLCRNC`` on
    its Crank-Nicolson, and ``$VARIABLES1``, ``$VARIABLES2`` and ``$OUTPUTS``
    run when ESATAN runs them.

    Parameters
    ----------
    deck
        The analysis file.
    directory
        The folder for the results, created if needed; by default
        ``<deck>_pycanha`` beside the deck.  It receives

        * ``<deck>.h5``: every solution and the final temperatures, in kelvin
          (:func:`pycanha.io.load_results` reads it);
        * ``<deck>_<solution>_T.csv``: a row per output time and a column per
          node, temperatures in the deck's own scale, as ESATAN prints them;
        * ``<deck>_diagnostics.txt``: every note and warning of the run;
        * the files the deck itself writes (``PRNCSV``, ``DMPTMD``,
          ``SAVET``), under the names the deck gives them, and its reports in
          ``<deck>_listing.out``.

        Files of these names are replaced, and the results of an earlier run of
        the deck are removed before solving.  ``FETCHT`` looks for its file here
        first and then beside the deck.
    allow
        Unsupported constructs to go on without, by the names
        :class:`DeckNotSupportedError` gives.  Their statements are left out,
        each with a diagnostic when the run reaches it; a specification such as
        ``SAVE`` takes its whole block with it.
    entities
        The nodal entities saved at every output time, by ESATAN name.
    csv
        Those of ``entities`` also written as CSV files.
    iteration
        ``"direct"`` solves each time step to convergence; ``"esatan"``
        iterates it node by node as ESATAN does, to the deck's ``RELXCA``.  A
        deck with a heater whose power follows a temperature is always
        iterated as ESATAN does.
    argument_mismatch
        What to do with a literal of another type than the routine it is
        passed to takes, such as ``20.0`` where it takes ``20.0D0``.
        ESATAN-TMS reads its memory as the other type, which for ``20.0`` is
        practically zero.  ``"refuse"`` lists them with the deck's mistakes;
        ``"convert"`` takes the value as written, with a warning.
    temperature_units, relocate_includes
        As in :meth:`pycanha.io.ESATANReader.parse_analysis_file`.

    Raises
    ------
    DeckNotSupportedError
        Before solving, when the deck asks for something pycanha does not do,
        or has a mistake that shows without running it.
    OpsError
        When a statement fails as it runs.  What was solved until then is
        saved first, as it is after any other error.
    """
    deck = Path(deck)
    saved, tables = _entity_names(entities), _entity_names(csv)
    if not set(tables) <= set(saved):
        msg = f"csv {tables} must be among the entities saved, {saved}"
        raise ValueError(msg)
    diagnostics = DiagnosticCollector(source=deck.name, operation="Run ESATAN analysis file")
    model = ThermalModel(deck.stem)
    reader = ESATANReader(model, operations="keep", argument_mismatch=argument_mismatch)
    reader.parse_analysis_file(
        deck, temperature_units=temperature_units, relocate_includes=relocate_includes
    )
    for item in reader.diagnostics:
        diagnostics.add(item.severity, item.code, item.message, line=item.line)

    program = _Program.read(deck, reader)
    _report_unused_controls(reader, program, diagnostics)
    view = _view(model, reader)
    allowed = {name.upper() for name in ([allow] if isinstance(allow, str) else allow)}
    folder = Path(directory) if directory is not None else deck.with_name(f"{deck.stem}_pycanha")
    listing = folder / f"{deck.stem}_listing.out"
    output = Output(folder, listing_name=listing.name, read_from=deck.parent)
    recorder = _Recorder(view, saved)
    operations = OpsRun(
        model,
        view,
        program.blocks,
        library=_library(),
        diagnostics=diagnostics,
        formulas=_data_block_formulas(view, reader, program),
        defines_heaters=program.defines_heaters(),
        submodels=calling_order(reader.submodels),
        iteration=iteration,
        output=output,
        argument_mismatch=argument_mismatch,
        skip=allowed,
        on_outputs=recorder.record,
    )
    define(operations.interpreter, program.routines)
    found = _reading_problems(reader) + program.problems(operations.interpreter, view)
    found += program.stale_data(reader)
    found += program.conductors_of_two_models(reader, view, operations.formulas)
    problems = [p for p in found if p.allow is None or p.allow.upper() not in allowed]
    if problems:
        raise DeckNotSupportedError(deck, problems)
    if program.events:
        diagnostics.unsupported("DECK_EVENTS", f"{_NO_EVENTS}; the block is left out")

    _make_ready(folder, deck, listing, diagnostics)
    try:
        operations.run()
    except OpsStop as stop:
        diagnostics.info("DECK_STOP", f"the deck ended the run: {stop}", line=stop.line)
    except (Exception, KeyboardInterrupt) as error:
        diagnostics.error("DECK_RUN_FAILED", f"{type(error).__name__}: {error}")
        if isinstance(error, OpsUnsupportedError) and error.code in _MISMATCHES:
            error.add_note(f"To take the value as written: {_CONVERT}")
        elif isinstance(error, OpsUnsupportedError) and not error.partial:
            error.add_note(f"To run the deck without it: allow=({error.construct!r},)")
        output.close()
        _save(deck, folder, model, recorder, tables, diagnostics)
        error.add_note(f"What was solved until then is saved in {folder}")
        raise
    output.close()
    if not recorder.solutions:
        diagnostics.warning("DECK_NOTHING_SOLVED", "the deck reached no output of a solution")
    return _save(deck, folder, model, recorder, tables, diagnostics)


# -- reading the deck --------------------------------------------------------------


@dataclass
class _Program:
    """The operations blocks of a deck, parsed, and what is wrong with their text."""

    #: Of each block, one for each model that has it, in the order they run.
    blocks: dict[str, list[ir.Block]] = field(default_factory=dict)
    routines: list[UserRoutine] = field(default_factory=list)
    errors: list[OpsError] = field(default_factory=list)
    #: The statements of each block by line, to show where a problem is.
    statements: dict[tuple[str, int], str] = field(default_factory=dict)
    events: list[str] = field(default_factory=list)

    @classmethod
    def read(cls, deck: Path, reader: ESATANReader) -> _Program:
        program = cls()
        texts = reader.block_texts
        program.events = code_lines(texts.get("$EVENTS", ""))
        for name in (*_BLOCKS, "$SUBROUTINES"):
            text = texts.get(name, "")
            if not text.strip():
                continue
            for model, _, part in split_operations(text):
                submodel = reader.submodels[model - 1] if model else ""
                program._read_part(deck, name, submodel, part)
        return program

    def _read_part(self, deck: Path, name: str, submodel: str, text: str) -> None:
        """Parse the block ``name`` of the main model or of ``submodel``."""
        source = f"{deck.name} {name}" + (f" of {submodel}" if submodel else "")
        try:
            for line in logical_lines(text, source=source):
                self.statements[source, line.line] = line.text
            if name == "$SUBROUTINES":
                self.routines += parse_subroutines(text, source=source, submodel=submodel)
            else:
                block = parse_block(text, name=name, source=source, submodel=submodel)
                self.blocks.setdefault(name, []).append(block)
        except OpsError as error:
            self.errors.append(error)

    def changed_names(self) -> list[tuple[ir.Block, ir.Stmt, str]]:
        """Every name of the model the blocks and routines give a value."""
        return changed_names(chain(*self.blocks.values()), self.routines, _library())

    def stale_data(self, reader: ESATANReader) -> list[DeckProblem]:
        """What the blocks change of which the data blocks' formulas keep the first value.

        The reader puts an INTEGER constant into the formula by its value, and
        pycanha interpolates in its own copy of an array.  A control constant
        given by an expression, which ESATAN computes again in ``$VARIABLES1``,
        keeps its value too.
        """
        text = " ".join(
            _STRING_RE.sub("", line).partition("#")[0]
            for name in ("$LOCALS", "$CONDUCTORS")
            for line in reader.block_texts.get(name, "").splitlines()
        )
        used = {name.upper() for name in _NAME_RE.findall(text)} | reader.node_formula_names
        arrays = {name.upper() for name in (*reader.array_definitions, *reader.tables)}
        folded = {name.upper() for name in reader.folded_constants}
        kept = used & (arrays | folded)
        controls = {name.upper() for name in reader.control_constants}
        blocks = list(chain(*self.blocks.values()))
        reached = reached_routines(blocks, self.routines)
        of_expression = controls & {name.upper() for name in reader.derived_constants}
        found = []
        for name in _SET_BY_THE_RUN:
            for one in reader.computed_from(name):
                message = f"{one} is computed from {name}, which changes as the solution goes"
                error = OpsUnsupportedError("constant that follows the solution", message)
                found.append(self._problem(error, None))
        for body, stmt, name in changed_names(blocks, reached, _library()):
            computed = [one.upper() for one in reader.computed_from(name)]
            message = ""
            if name in kept:
                message = (
                    f"{name} is changed by the operations blocks, and the formulas of the data "
                    "blocks that read it would keep the value of the deck"
                )
            elif name in of_expression:
                message = (
                    f"{name} is changed by the operations blocks, and has an expression in the "
                    "data blocks, computed again in $VARIABLES1: the value would not last"
                )
            elif stale := [one for one in computed if one in kept or one in controls]:
                message = (
                    f"{name} is changed by the operations blocks, and {stale[0]}, which the data "
                    "blocks compute from it, would keep the value of the deck"
                )
            elif computed and (name in controls or name in CONTROL_DEFAULTS):
                message = (
                    f"{name} is changed by the operations blocks, and {computed[0]}, which "
                    "$CONSTANTS computes from it, would keep the value of the deck"
                )
            if message:
                error = OpsUnsupportedError("changed data of a formula", message)
                found.append(self._problem(error.at(stmt.line, body.source), None))
        return found

    def is_read(self, reader: ESATANReader, name: str) -> bool:
        """Whether anything of the deck names a constant, besides its own definition."""
        upper = name.upper()
        if any(upper == one.upper() for read in reader.derived_constants.values() for one in read):
            return True
        # A statement of the submodel that defines it has the name without the submodel's.
        names = re.compile(rf"(?<![A-Z0-9_])({upper}|{upper.rpartition('__')[2]})(?![A-Z0-9_])")
        data = (reader.block_texts.get(one, "") for one in ("$LOCALS", "$NODES", "$CONDUCTORS"))
        return any(names.search(text.upper()) for text in (*data, *self.statements.values()))

    def conductors_of_two_models(
        self, reader: ESATANReader, view: ThermalModelView, formulas: DataBlockFormulas
    ) -> list[DeckProblem]:
        """The conductors that two models give by an expression, to be evaluated one by one.

        ESATAN evaluates the expression of each part with the statements of its
        model.  pycanha holds the sum, evaluated once: the same, unless
        something changes between the two.
        """
        blocks = list(self.blocks.get("$VARIABLES1", ()))
        placed = any(isinstance(stmt, ir.Genmor) for one in blocks for stmt in one.statements())
        reached = reached_routines(blocks, self.routines)
        changed = changed_places(blocks, reached, _library(), view)
        found = []
        for kind, *ends in sorted(reader.shared_conductors, key=str):
            place = (kind, *sorted(view.key_of(end) for end in ends))
            if placed or formulas.reads(place, changed):
                message = (
                    f"{kind}({', '.join(map(str, ends))}) is given by an expression in two models, "
                    "and $VARIABLES1 changes what it reads or says GENMOR: pycanha holds one "
                    "conductor and evaluates it once, ESATAN each part with its model"
                )
                found.append(DeckProblem(message, None, "data blocks", ""))
        return found

    def problems(self, interpreter: Interpreter, view: ThermalModelView) -> list[DeckProblem]:
        """What the blocks ask for that ``interpreter`` cannot run on ``view``.

        A block that cannot be parsed has no statements to leave out: nothing
        allows its error.
        """
        found = []
        if self.events:
            found.append(DeckProblem(_NO_EVENTS, "$EVENTS", "$EVENTS", self.events[0]))
        found += [self._problem(error, None) for error in self.errors]
        for error in check(interpreter, view, chain(*self.blocks.values()), self.routines):
            allow = error.construct if isinstance(error, OpsUnsupportedError) else None
            found.append(self._problem(error, None if error.code in _MISMATCHES else allow))
        return found

    def defines_heaters(self) -> bool:
        """Whether a block that runs during a solution may define a heater."""
        names = ("$VARIABLES1", "$VARIABLES2", "$OUTPUTS")
        blocks = list(chain.from_iterable(self.blocks.get(name, ()) for name in names))
        bodies = [*blocks, *(routine.body for routine in reached_routines(blocks, self.routines))]
        return any(
            isinstance(stmt, ir.Call) and stmt.name.upper() in DEFINITIONS
            for body in bodies
            for stmt in body.statements()
        )

    def _problem(self, error: OpsError, allow: str | None) -> DeckProblem:
        block = error.source.rpartition(" $")[2]
        where = f"${block} line {error.line}" if error.line else "$CONTROL"
        statement = self.statements.get((error.source, error.line), "")
        way = f"; {_CONVERT} takes it as written" if error.code in _MISMATCHES else ""
        return DeckProblem(error.message + way, allow, where, statement)


def _reading_problems(reader: ESATANReader) -> list[DeckProblem]:
    """What the reader could not read, each allowed by its diagnostic's code."""
    return [
        DeckProblem(
            item.message,
            None if item.code in _MISMATCHES else item.code,
            f"line {item.line}" if item.line else "data blocks",
        )
        for item in reader.diagnostics
        if item.severity in (Severity.UNSUPPORTED, Severity.ERROR)
    ]


def _problems_text(deck: Path, problems: Sequence[DeckProblem]) -> str:
    """The message of :class:`DeckNotSupportedError`: each problem once, with its places."""
    places: dict[tuple[str | None, str], list[str]] = {}
    for problem in problems:
        place = f"{problem.where}: {problem.statement}" if problem.statement else problem.where
        places.setdefault((problem.allow, problem.message), []).append(place)
    lines = [f"{deck.name} was not solved: pycanha cannot run all it asks for."]
    allowed = list(dict.fromkeys(allow for allow, _ in places if allow is not None))
    for title, wanted in (
        ("What pycanha does not do yet:", True),
        ("What has to be changed in the deck:", False),
    ):
        chosen = {key: found for key, found in places.items() if (key[0] is not None) is wanted}
        if chosen:
            lines += ["", title]
        for (allow, message), found in chosen.items():
            lines.append(f"  {message}" if allow is None else f"  [{allow}] {message}")
            lines += [f"      {place}" for place in found[:_MOST_PLACES]]
            if len(found) > _MOST_PLACES:
                lines.append(f"      and {len(found) - _MOST_PLACES} more")
    if allowed:
        lines += [
            "",
            "If the results can do without those statements, leave them out with",
            f"  allow={tuple(allowed)!r}",
        ]
    return "\n".join(lines)


def _report_unused_controls(
    reader: ESATANReader, program: _Program, diagnostics: DiagnosticCollector
) -> None:
    unused = {
        name
        for name, value in _controls(reader).items()
        if name not in _CONTROLS_USED and value != CONTROL_DEFAULTS.get(name)
    }
    for _, _, name in program.changed_names():
        if name in CONTROL_CONSTANTS and name not in _CONTROLS_USED and name not in _CONTROLS_TOLD:
            unused.add(name)
    if unused:
        diagnostics.warning(
            "DECK_CONTROL_NOT_USED",
            f"{', '.join(sorted(unused))}: pycanha's solution does not use these control constants",
        )


def _make_ready(folder: Path, deck: Path, listing: Path, diagnostics: DiagnosticCollector) -> None:
    """The folder of the results, without those of an earlier run.

    Only the files this module names are removed; the deck's own files of an
    earlier run (``PRNCSV``, ``DMPTMD``) are listed, for the deck may read one.
    """
    folder.mkdir(parents=True, exist_ok=True)
    kinds, entities = "|".join(_KINDS.values()), "|".join(ESATAN_NODE_ATTRS)
    own = re.compile(
        rf"{re.escape(deck.stem)}(_({kinds})(_\d+)?_({entities})\.csv|_diagnostics\.txt|\.h5)"
    )
    left = []
    for path in sorted(folder.iterdir()):
        if path == listing or own.fullmatch(path.name):
            try:
                path.unlink()
            except PermissionError as error:
                msg = f"{path}, of an earlier run, cannot be replaced: is it open somewhere?"
                raise PermissionError(msg) from error
        elif re.fullmatch(r"\.(csv|unf|tmd\d*)", path.suffix, re.IGNORECASE):
            left.append(path.name)
    if left:
        names = ", ".join(left[:_MOST_PLACES]) + (", ..." if len(left) > _MOST_PLACES else "")
        diagnostics.info(
            "DECK_EARLIER_FILES",
            f"{names}: in the results folder before the run; those the deck does not write "
            "again are of an earlier one",
        )


# -- the model as its blocks see it --------------------------------------------------


def _view(model: ThermalModel, reader: ESATANReader) -> ThermalModelView:
    return ThermalModelView(
        model,
        arrays={name: _array(array) for name, array in reader.array_definitions.items()}
        | {
            name: Table(name, table.points.ravel().tolist())
            for name, table in reader.tables.items()
            if len(table.variables) == 1
        },
        control={**_controls(reader), "TABS": reader.tabs},
        temperature_offset=reader.tabs,
        conductor_parts=reader.conductor_parts,
        conductors_read=reader.conductors_read,
        labels=reader.node_labels,
        deck_temperatures=reader.written_temperatures,
        types=dict.fromkeys(reader.untyped_integers, FType.INTEGER),
        inactive=reader.inactive_nodes,
    )


def _controls(reader: ESATANReader) -> dict[str, Value]:
    """The deck's control constants; a character one without its quotes."""
    return {
        name.upper(): value.strip("'\"") if isinstance(value, str) else value
        for name, value in reader.control_constants.items()
    }


def _array(array: DeckArray) -> FArray:
    """An array of ``$ARRAYS``; the elements the deck gives no value are undefined."""
    dims = array.dims if len(array.dims) > 1 else (array.length,)
    found = FArray(array.name, _ARRAY_TYPES[array.type], [(1, dim) for dim in dims], linear=True)
    for i, value in enumerate(array.values[: found.size]):
        found.store(i, value)
    return found


def _library() -> Library:
    """ESATAN's routines, with VFAC, which the reader applied to the view factors."""
    library = default_library()
    library.register(
        Routine("VFAC", (Param.CNAME,), lambda _context, _args: None, optional=1),
        replace=True,
    )
    return library


def _data_block_formulas(
    view: ThermalModelView, reader: ESATANReader, program: _Program
) -> DataBlockFormulas:
    """The expressions of the deck's data blocks, which the run evaluates again as ESATAN does."""

    def by_place[T](entities: Mapping[tuple[int | str, ...], T]) -> dict[Place, T]:
        return {
            (kind, *sorted(view.key_of(end) for end in ends)): value
            for (kind, *ends), value in entities.items()
        }

    def element(name: str, indices: Sequence[int]) -> Value | None:
        array = view.lookup(name)
        return array.element(indices).get() if isinstance(array, FArray) else None

    def initial(given: Collection[int]) -> dict[int, float]:
        nodes = {view.node_name(key) for key in given}
        found = reader.initial_temperatures({*nodes, *given}, element)
        return {view.key_of(node): value for node, value in found.items()}

    nodes = {view.key_of(node): node for node in reader.initial_temperatures()}

    def temperature(key: int) -> float:
        return reader.temperature_by_expression(nodes[key], element)

    def constant(name: str) -> float:
        try:
            return reader.constant_by_expression(name)
        except FortranError as exc:
            if not program.is_read(reader, name):
                return math.nan  # As ESATAN, which goes on: nothing takes it.
            msg = f"$CONSTANTS '{name}': its expression has no value now ({exc})"
            raise OpsRuntimeError(msg) from exc

    constants = [
        DerivedConstant(
            name,
            reader.constant_model(name),
            reads=frozenset(one.upper() for one in reads),
            compute=partial(constant, name),
        )
        for name, reads in reader.derived_constants.items()
        if name not in reader.control_constants
    ]
    read = read_places(program.blocks.get("$VARIABLES1", ()), program.routines, view)
    return DataBlockFormulas(
        view,
        fixed=by_place(reader.fixed_entities),
        initial=initial,
        temperature=temperature,
        models=by_place(reader.conductor_models),
        read=read,
        order=((kind, view.key_of(node)) for kind, node in reader.node_expressions),
        constants=constants,
    )


# -- the results -----------------------------------------------------------------------


def _entity_names(entities: Iterable[str]) -> list[str]:
    names = list(dict.fromkeys(entity.upper() for entity in entities))
    unknown = [name for name in names if name not in ESATAN_NODE_ATTRS]
    if unknown:
        msg = f"unknown nodal entities {unknown}; there are {sorted(ESATAN_NODE_ATTRS)}"
        raise ValueError(msg)
    return names


@dataclass
class _Solution:
    """The output times of one solution and the values of every node at each."""

    kind: str
    times: list[float]
    values: dict[str, list[np.ndarray]]


class _Recorder:
    """Keeps the nodes' values at every output time, one solution after another."""

    def __init__(self, view: ThermalModelView, entities: Sequence[str]) -> None:
        self.view = view
        self.nodes = np.array(view.node_numbers(), dtype=np.int64)
        self.attributes = {entity: ESATAN_NODE_ATTRS[entity].upper() for entity in entities}
        self.solutions: dict[str, _Solution] = {}

    def record(self) -> None:
        """The nodes as they are now, in the solution under way.

        Another solution starts when the kind changes or the time goes back;
        transients that follow one another (the orbits of a cycle) are one.
        """
        control = self.view.control
        kind = _KINDS[str(control["SOLVER"]).strip()]
        time = float(control.get("TIMEN", 0.0))
        solution = next(reversed(self.solutions.values()), None)
        if solution is None or solution.kind != kind or time < solution.times[-1]:
            solution = _Solution(kind, [], {entity: [] for entity in self.attributes})
            count = 1 + Counter(s.kind for s in self.solutions.values())[kind]
            self.solutions[kind if count == 1 else f"{kind}_{count}"] = solution
        solution.times.append(time)
        for entity, attribute in self.attributes.items():
            which = pcc.tmm.NodeAttribute.__members__[attribute]
            values = node_keys.get_values(self.view.tmm, which, self.nodes)
            solution.values[entity].append(values)

    def data_model(self, solution: _Solution) -> Any:
        """A solution as pycanha's own solvers leave theirs."""
        tmm = self.view.tmm
        numbers, submodels = node_keys.split_arrays(self.nodes)
        names = [""] * (int(submodels.max(initial=0)) + 1)
        for submodel in np.unique(submodels).tolist():
            names[submodel] = tmm.submodel_name(submodel)
        data: Any = pcc.tmm.DataModel(numbers.tolist(), submodels.tolist(), names)
        data.stefan_boltzmann = tmm.stefan_boltzmann
        for entity, attribute in self.attributes.items():
            series = getattr(data, attribute)
            series.resize(len(solution.times), len(self.nodes))
            series.times[:] = solution.times
            series.values[:] = solution.values[entity]
        return data


def _save(
    deck: Path,
    folder: Path,
    model: ThermalModel,
    recorder: _Recorder,
    tables: Sequence[str],
    diagnostics: DiagnosticCollector,
) -> DeckRun:
    """Write everything recorded so far, and the diagnostics."""
    store = model.tmm.thermal_data.models
    solutions = {}
    csv_files = []
    for name, solution in recorder.solutions.items():
        solutions[name] = store.add_model(name, recorder.data_model(solution))
        for entity in tables:
            path = folder / f"{deck.stem}_{name}_{entity}.csv"
            _write_csv(path, entity, solution, recorder)
            csv_files.append(path)
    results = folder / f"{deck.stem}.h5"
    save_results(model, results, models=list(solutions))
    report = folder / f"{deck.stem}_diagnostics.txt"
    report.write_text(diagnostics.render(), encoding="utf-8")
    clean = diagnostics.worst_severity() is Severity.INFO
    level = log.LogLevel.INFO if clean else log.LogLevel.WARN
    log.log(level, f"{diagnostics.headline()}; results and diagnostics: {folder}")
    return DeckRun(model, solutions, diagnostics, folder, results, tuple(csv_files))


def _write_csv(path: Path, entity: str, solution: _Solution, recorder: _Recorder) -> None:
    """One entity of one solution: ``TIME,T1,T2...``, temperatures in the deck's scale."""
    values = np.array(solution.values[entity])
    if entity == "T":
        values = values - recorder.view.temperature_offset
    labels = [node_keys.label(recorder.view.tmm, key) for key in recorder.nodes.tolist()]
    columns = [f"{entity}:{label}" if ":" in label else f"{entity}{label}" for label in labels]
    np.savetxt(
        path,
        np.column_stack([solution.times, values]),
        fmt="%.10g",
        delimiter=",",
        header=",".join(["TIME", *columns]),
        comments="",
    )
