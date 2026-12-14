"""Finding the files an analysis case names.

An analysis case names its template, the analysis file the source tool writes,
a working directory and other inputs, often by absolute paths on the machine
the model was made on.  The rules here:

* An absolute path is taken as written.  With *relocate*, a path that is not
  found is looked for under one *old root -> new root* pair chosen for the read,
  as the includes of a file are (:mod:`..includes`): the new root is the folder
  of the case file or one of its parents, and the pair is the one under which
  most of the paths the read names are found.
* A relative path is looked for in the case's working directory only, as the
  source tool does (a template next to the case file and not in the working
  directory is refused by it).  A case without a working directory works in
  the source tool's own folder for it, which is not looked up: its relative
  files have no place.  A relative working directory is taken from the case
  file's folder (not established).
* A file that is not found is placed where it would be, so the analysis file
  -- an output, which exists only once it has been generated -- has a path.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..includes import _common_tail, _folded, _pure
from .analysis import CaseFile, CaseFiles

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from .analysis import AnalysisCaseState

__all__ = ["FILE_ATTRIBUTES", "FileLocator", "case_files", "written_paths"]

#: The attributes naming one input file, and the role each is reported under.
_SINGLE_INPUTS = (
    ("TEMPLATE_FILE", "template_file"),
    ("GLOBAL_FILE", "global_file"),
    ("FLUID_PROPERTY_LIB", "fluid_property_lib"),
    ("INITIAL_CONDITION_FILE", "initial_condition_file"),
)

#: Deprecated single-file attributes, kept with the rest.
_DEPRECATED = ("ELEMUSER_FILE", "USRLIB_FILE", "USRNOD_FILE")


class FileLocator:
    """Finds the files the analysis cases of one read name."""

    def __init__(self, root: str | Path, *, relocate: bool, written: Iterable[str] = ()) -> None:
        self.root = Path(root).resolve()
        self.relocate = relocate
        self.pair: tuple[tuple[str, ...], Path] | None = None
        """The old root (its parts, folded) and the new root, when one is chosen."""
        self.label = ""
        """The old root as written."""
        if relocate:
            self._choose(written)

    def locate(self, raw: str, bases: Sequence[Path] = ()) -> tuple[Path | None, bool, bool]:
        """Where *raw* is: its path, whether it exists, whether it was relocated.

        A relative path is taken from the first of *bases*; without one it has
        no place (None).
        """
        text = raw.strip()
        if not text:
            return None, False, False
        pure = _pure(text)
        if pure.is_absolute():
            path = Path(text)
            if path.exists() or self.pair is None:
                return path, path.exists(), False
            old, new = self.pair
            parts = pure.parts
            if _folded(parts[: len(old)]) != old or len(parts) <= len(old):
                return path, False, False
            moved = new.joinpath(*parts[len(old) :])
            return moved, moved.exists(), True
        if not bases:
            return None, False, False
        candidate = bases[0].joinpath(*pure.parts)
        return candidate, candidate.exists(), False

    def _choose(self, written: Iterable[str]) -> None:
        folders = [self.root.parent, *self.root.parent.parents]
        counts: dict[tuple[tuple[str, ...], Path], int] = {}
        labels: dict[tuple[tuple[str, ...], Path], str] = {}
        for raw in written:
            pure = _pure(raw)
            parts = pure.parts
            if not pure.is_absolute() or Path(raw.strip()).exists():
                continue
            for cut in range(1, len(parts)):
                for folder in folders:
                    if folder.joinpath(*parts[cut:]).exists():
                        key = (_folded(parts[:cut]), folder)
                        counts[key] = counts.get(key, 0) + 1
                        labels.setdefault(key, str(type(pure)(*parts[:cut])))
        if counts:
            best = max(counts, key=lambda key: (counts[key], _common_tail(key[0], key[1].parts)))
            self.pair, self.label = best, labels[best]


def case_files(
    state: AnalysisCaseState,
    locator: FileLocator,
    *,
    missing: Callable[[CaseFile], None],
    relative: Callable[[CaseFile], None],
) -> CaseFiles:
    """The files *state* names, found; *missing* hears of every input not found.

    *relative* hears of an initial-condition file given by a relative path,
    which the source tool asks to be absolute.
    """

    def found(key: str, role: str, raw: str, bases: Sequence[Path] = ()) -> CaseFile:
        attribute = state.attributes.get(key)
        path, exists, relocated = locator.locate(raw, bases)
        return CaseFile(
            role=role,
            written=raw,
            path=path,
            exists=exists,
            relocated=relocated,
            source=attribute.source if attribute else "",
            line=attribute.line if attribute else 0,
        )

    def text(key: str) -> str:
        value = state.value(key)
        return value if isinstance(value, str) else ""

    def listed(key: str) -> tuple[str, ...]:
        value = state.value(key)
        items = value if isinstance(value, tuple) else ()
        return tuple(item for item in items if isinstance(item, str))

    working = None
    if text("WORKING_DIRECTORY"):
        working = found(
            "WORKING_DIRECTORY",
            "working_directory",
            text("WORKING_DIRECTORY"),
            (locator.root.parent,),
        )
    bases = (working.path,) if working is not None and working.path is not None else ()

    singles: dict[str, CaseFile | None] = {}
    for key, role in _SINGLE_INPUTS:
        raw = text(key)
        singles[key] = found(key, role, raw, bases) if raw else None
    initial = singles["INITIAL_CONDITION_FILE"]
    if initial is not None and not _pure(initial.written).is_absolute():
        relative(initial)
    analysis = None
    if text("ANALYSIS_FILE"):
        analysis = found("ANALYSIS_FILE", "analysis_file", text("ANALYSIS_FILE"), bases)
    user_files = tuple(
        found("USER_FILES", "user_files", raw, bases) for raw in listed("USER_FILES")
    )
    link_libs = tuple(found("LINK_LIBS", "link_libs", raw, bases) for raw in listed("LINK_LIBS"))
    deprecated = tuple(
        found(key, key.lower(), text(key), bases) for key in _DEPRECATED if text(key)
    )
    time = state.value("INITIAL_CONDITION_TIME")
    files = CaseFiles(
        working_directory=working,
        template=singles["TEMPLATE_FILE"],
        analysis=analysis,
        global_file=singles["GLOBAL_FILE"],
        user_files=user_files,
        link_libs=link_libs,
        fluid_property_lib=singles["FLUID_PROPERTY_LIB"],
        initial_condition=initial,
        initial_condition_time=float(time) if isinstance(time, float) else 0.0,
        deprecated=deprecated,
    )
    for item in files.missing_inputs():
        missing(item)
    return files


#: Every attribute that names a file or a folder.
FILE_ATTRIBUTES = (
    "WORKING_DIRECTORY",
    "ANALYSIS_FILE",
    *(key for key, _ in _SINGLE_INPUTS),
    "USER_FILES",
    "LINK_LIBS",
    *_DEPRECATED,
)


def written_paths(state: AnalysisCaseState) -> list[str]:
    """Every path *state* names, for choosing a relocation."""
    out: list[str] = []
    for key in FILE_ATTRIBUTES:
        value = state.value(key)
        items = value if isinstance(value, tuple) else (value,)
        out.extend(item for item in items if isinstance(item, str) and item.strip())
    return out
