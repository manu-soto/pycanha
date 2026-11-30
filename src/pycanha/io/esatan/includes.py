"""Finding the files an ESATAN model includes.

Shared by the ``.erg`` ``INCLUDE`` and the ``.d`` ``$INCLUDE``.  A model often
names its files by absolute paths on the machine it was written on, so a model
moved to another folder or another machine finds none of them.  The rules:

* An include that cannot be found raises, and so does an include cycle: a
  model with a file missing is not the model, and reading the rest would hide
  that.
* With ``relocate=True``, one *old root -> new root* pair is chosen for the
  read and applied to every include that is not found where it says.  The new
  root is the folder of the root file or one of its parents; the old root is
  the start of the include paths that it replaces.  The pair chosen is the one
  under which most includes of the root file are found, and among those the
  one whose two roots end in the most folder names in common.  An include that
  is still not found raises.
* A relative path is looked for next to the including file, then next to the
  root file (the folder the model is read from).  ``use_relative_path`` makes
  it relative to the folder of the last include given by an absolute path.

Paths written with backslashes or a drive letter are split as Windows paths on
every system, so a model written on Windows can be relocated on any of them.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING

from .errors import EsatanParseError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

__all__ = ["IncludeResolver"]


def _pure(raw: str) -> PureWindowsPath | PurePosixPath:
    """*raw* as a Windows path when it is written as one, else as a POSIX path."""
    text = raw.strip()
    windows = PureWindowsPath(text)
    return windows if "\\" in text or windows.drive else PurePosixPath(text)


def _split(raw: str) -> tuple[bool, tuple[str, ...]]:
    """Whether *raw* is absolute, and its parts (the anchor first, if any)."""
    pure = _pure(raw)
    return pure.is_absolute(), pure.parts


def _folded(parts: Iterable[str]) -> tuple[str, ...]:
    return tuple(part.lower() for part in parts)


def _common_tail(first: Sequence[str], second: Sequence[str]) -> int:
    """How many trailing names two paths share, ignoring case."""
    count = 0
    for a, b in zip(reversed(first), reversed(second), strict=False):
        if a.lower() != b.lower():
            break
        count += 1
    return count


class IncludeResolver:
    """Resolves the includes of one read, relocating them if asked to."""

    def __init__(
        self,
        root: str | Path,
        *,
        relocate: bool = False,
        suffixes: Sequence[str] = ("",),
        on_relocated: Callable[[str, Path], None] | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.relocate = relocate
        self.suffixes = tuple(suffixes)
        self._on_relocated = on_relocated
        self._root_includes: tuple[str, ...] = ()
        self._pair: tuple[tuple[str, ...], Path] | None = None
        self._pair_label = ""
        self._pair_chosen = False
        self._last_absolute_folder: Path | None = None

    def set_root_includes(self, raws: Iterable[str]) -> None:
        """The includes the root file itself names, which choose the relocation."""
        self._root_includes = tuple(raws)

    def resolve(
        self, raw: str, including: Path, *, line: int = 0, use_relative_path: bool = False
    ) -> Path:
        """The file *raw* names, included from line *line* of *including*.

        Raises :class:`EsatanParseError` when there is none.
        """
        found = self._find(raw, including, use_relative_path=use_relative_path)
        if found is None:
            where = f"{including}:{line}" if line else str(including)
            msg = f"{where}: included file not found: {raw!r}" + self._hint(raw)
            raise EsatanParseError(msg)
        if _split(raw)[0]:
            self._last_absolute_folder = found.parent
        return found

    # -- lookup ----------------------------------------------------------------

    def _existing(self, path: Path) -> Path | None:
        for suffix in self.suffixes:
            attempt = path.with_name(path.name + suffix)
            if attempt.is_file():
                return attempt.resolve()
        return None

    def _find(self, raw: str, including: Path, *, use_relative_path: bool) -> Path | None:
        absolute, parts = _split(raw)
        if not absolute:
            tail = Path(*parts) if parts else Path()
            folders = (
                [self._last_absolute_folder or self.root.parent]
                if use_relative_path
                else [including.parent, self.root.parent]
            )
            for folder in folders:
                found = self._existing(folder / tail)
                if found is not None:
                    return found
            return None
        found = self._existing(Path(raw.strip()))
        if found is not None or not self.relocate:
            return found
        pair = self._relocation()
        if pair is None:
            return None
        return self._relocated(parts, pair)

    def _relocated(self, parts: Sequence[str], pair: tuple[tuple[str, ...], Path]) -> Path | None:
        old, new = pair
        if _folded(parts[: len(old)]) != old or len(parts) <= len(old):
            return None
        return self._existing(new.joinpath(*parts[len(old) :]))

    # -- choosing the relocation -------------------------------------------------

    def _relocation(self) -> tuple[tuple[str, ...], Path] | None:
        if not self._pair_chosen:
            self._pair_chosen = True
            chosen = self._choose_pair()
            if chosen is not None:
                self._pair, self._pair_label = chosen
                if self._on_relocated is not None:
                    self._on_relocated(self._pair_label, self._pair[1])
        return self._pair

    def _choose_pair(self) -> tuple[tuple[tuple[str, ...], Path], str] | None:
        """The relocation pair, and its old root as the root file writes it."""
        folders = [self.root.parent, *self.root.parent.parents]
        counts: dict[tuple[tuple[str, ...], Path], int] = {}
        labels: dict[tuple[tuple[str, ...], Path], str] = {}
        for raw in self._root_includes:
            pure = _pure(raw)
            parts = pure.parts
            if not pure.is_absolute() or self._existing(Path(raw.strip())) is not None:
                continue
            for cut in range(1, len(parts)):
                for folder in folders:
                    if self._existing(folder.joinpath(*parts[cut:])) is not None:
                        key = (_folded(parts[:cut]), folder)
                        counts[key] = counts.get(key, 0) + 1
                        labels.setdefault(key, str(type(pure)(*parts[:cut])))
        if not counts:
            return None
        best = max(counts, key=lambda key: (counts[key], _common_tail(key[0], key[1].parts)))
        return best, labels[best]

    def _hint(self, raw: str) -> str:
        if self.relocate:
            return ""
        absolute, parts = _split(raw)
        if not absolute:
            return ""
        chosen = self._choose_pair() if self._root_includes else None
        found = self._relocated(parts, chosen[0]) if chosen is not None else None
        if found is None:
            return ""
        return f"; with relocate_includes=True it would be read from {found}"
