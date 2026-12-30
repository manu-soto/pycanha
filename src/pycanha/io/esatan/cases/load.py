"""Load an ESATAN analysis case: its files read in order, its specification, its coverage.

An analysis case is the product of several files run in order on one model
database -- the geometry, the radiative cases, the analysis cases -- so
:func:`load_case` takes them in that order and reads each onto one
:class:`~.session.WorkbenchSession`.  It returns a :class:`Case`: the
analysis case and the radiative cases it uses, as frozen specifications, the
geometry, and one :class:`~pycanha.io.coverage.CoverageReport` joining what
every read met and reported.

Every reader runs non-strict, so the report is complete; with ``strict=True``
one :class:`~pycanha.io.coverage.CaseCoverageError` then lists every construct
that may change the results and is not in ``allow``.  Syntax errors and
missing includes raise at once, whatever *strict* says.

``products`` says what thermal model the case comes with: ``"none"``, the
specifications only; ``"esatan"``, the analysis file the source tool generated
for the case, checked against what the case's files say (:mod:`.products`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from pycanha.io.coverage import CoverageReport, CoverageTable, erg_rows
from pycanha.io.errors import ModelReadError

from ..lang.diagnostics import DiagnosticCollector
from .ere import read_esatan_ere
from .ere_coverage import ere_rows
from .erk import read_esatan_erk
from .erk_coverage import erk_rows
from .products import deck_rows, esatan_products
from .session import WorkbenchSession, read_erg_session

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from pycanha import orbit as orb
    from pycanha.io.diagnostics import Diagnostic

    from .analysis import AnalysisCaseSpec
    from .mission import PositionSpec
    from .specs import RadiativeCaseSpec

__all__ = ["PRODUCTS", "Case", "CaseMissionError", "CaseSelectionError", "load_case"]

#: What :func:`load_case` can give a case as its thermal model today
#: (``"pycanha"``, a model built from the case's inputs, is planned).
PRODUCTS = ("none", "esatan")

#: The rules a mission is built under (see the orbit module).
PARITIES = ("esatan", "physical")

#: The case-file kinds, by file suffix.
_KINDS = {".erg": "erg", ".erk": "erk", ".ere": "ere"}


class CaseSelectionError(ModelReadError):
    """The files hold no case of the name asked for, or several where none was named."""


class CaseMissionError(ModelReadError):
    """A radiative case has no mission, because its file's mission was not read."""


@dataclass(frozen=True, kw_only=True)
class Case:
    """An ESATAN analysis case, as its files define it."""

    name: str
    """The analysis case, or the radiative case of a file set without one."""
    files: tuple[Path, ...]
    """The files read, in order."""
    session: WorkbenchSession
    """What the files declared and built, for a caller that needs more than the case."""
    analysis: AnalysisCaseSpec | None
    """None for a file set without an analysis case."""
    radiative_cases: Mapping[str, RadiativeCaseSpec]
    """The radiative cases the analysis case uses, in its order."""
    thermal_model: Any
    """The thermal model the products give; None for ``products="none"``."""
    report: CoverageReport
    products: str
    parity: Literal["esatan", "physical"]

    @property
    def geometry(self) -> object | None:
        """The geometry model the geometry file built; None when no geometry file was read."""
        return self.session.geometry

    def radiative_case(self, name: str | None = None) -> RadiativeCaseSpec:
        """The radiative case *name*; without one, the case's only radiative case."""
        if name is not None:
            return self.radiative_cases[name]
        if len(self.radiative_cases) != 1:
            names = ", ".join(self.radiative_cases) or "none"
            msg = f"{self.name} uses radiative cases {names}; name the one wanted"
            raise CaseSelectionError(msg)
        return next(iter(self.radiative_cases.values()))

    def mission(self, name: str | None = None) -> orb.Mission:
        """The mission of the radiative case *name*, built under the case's parity.

        Raises :class:`CaseMissionError` when the radiative case has none, and
        the mission's own error, naming every refusal, when it cannot be built.
        """
        return self._mission(name)[0]

    def timeline(self, name: str | None = None) -> orb.Timeline:
        """The positions of the radiative case *name* along its mission, as its file asks."""
        mission, positions = self._mission(name)
        return positions.timeline(mission)

    def _mission(self, name: str | None) -> tuple[orb.Mission, PositionSpec]:
        spec = self.radiative_case(name)
        if spec.mission is not None:
            return spec.mission.to_mission(self.parity)
        if spec.mission_type != "orbital":
            msg = f"radiative case {spec.name} has no mission: its type is {spec.mission_type}"
            raise CaseMissionError(msg)
        refused = [
            entry.describe()
            for entry in self.report.entries
            if entry.row is not None
            and entry.row.file_kind == "erk"
            and "MISSION" in entry.construct.upper()
        ]
        why = "; ".join(refused) if refused else "its file defines no mission"
        msg = f"radiative case {spec.name} has no mission: {why}"
        raise CaseMissionError(msg)


def load_case(
    *files: str | Path,
    analysis_case: str | None = None,
    radiative_case: str | None = None,
    products: Literal["none", "esatan", "pycanha"] = "none",
    parity: Literal["esatan", "physical"] = "esatan",
    strict: bool = False,
    allow: Collection[str] = (),
    relocate_includes: bool = False,
    on_diagnostic: Callable[[Diagnostic], None] | None = None,
) -> Case:
    """Read an analysis case's files, in the order the source tool runs them.

    *files* are the geometry file (``.erg``, first, at most one), then the
    radiative-case files (``.erk``) and the analysis-case files (``.ere``) in
    the order they are run.  The case is *analysis_case*, or the only analysis
    case the files define; a file set without one gives the radiative case
    *radiative_case*, or its only one.  With *strict*, every construct read
    with a possible effect on the results and not in *allow* (codes or
    constructs) is raised at once, as one :class:`CaseCoverageError`.
    """
    paths = tuple(Path(item) for item in files)
    kinds = _kinds(paths)
    if products == "pycanha":
        msg = (
            'products="pycanha" builds the thermal model from the case\'s inputs, which is not '
            'available yet; use "none" or "esatan"'
        )
        raise NotImplementedError(msg)
    if products not in PRODUCTS:
        msg = f"products = {products!r} is not one of {', '.join(PRODUCTS)}"
        raise ValueError(msg)
    if parity not in PARITIES:
        msg = f"parity = {parity!r} is not one of {', '.join(PARITIES)}"
        raise ValueError(msg)

    reads: list[tuple[str, Sequence[Diagnostic], Any]] = []
    session = WorkbenchSession()
    for path, kind in zip(paths, kinds, strict=True):
        if kind == "erg":
            session, collector = read_erg_session(
                path, on_diagnostic=on_diagnostic, relocate_includes=relocate_includes
            )
            reads.append((kind, collector.items, None))
            continue
        reader = read_esatan_erk if kind == "erk" else read_esatan_ere
        read = reader(
            path,
            session=session,
            on_diagnostic=on_diagnostic,
            relocate_includes=relocate_includes,
        )
        reads.append((kind, read.diagnostics.items, read.tally))

    analysis = _analysis(session, analysis_case, radiative_case)
    radiative = _radiative(session, analysis, radiative_case)
    name = analysis.name if analysis is not None else next(iter(radiative), session.model_name)
    checks = DiagnosticCollector(
        source=analysis.source if analysis is not None else str(paths[-1]),
        operation="Load an ESATAN case",
        on_diagnostic=on_diagnostic,
    )
    _property_environment(session, radiative, checks)
    reads.append(("ere", checks.items, None))
    thermal_model = None
    if products == "esatan":
        if analysis is None:
            msg = (
                'products="esatan" reads the analysis file of an analysis case; the files '
                "define none"
            )
            raise CaseSelectionError(msg)
        deck_checks = DiagnosticCollector(
            source=analysis.source,
            operation="Check an ESATAN analysis file against its case",
            on_diagnostic=on_diagnostic,
        )
        single = next(iter(radiative.values())) if len(radiative) == 1 else None
        thermal_model, deck = esatan_products(
            analysis,
            single,
            deck_checks,
            relocate_includes=relocate_includes,
            on_diagnostic=on_diagnostic,
        )
        reads.append(("d", deck, None))
        reads.append(("ere", deck_checks.items, None))
    report = CoverageReport(_table("erg" in kinds, products == "esatan"), name=name)
    for kind, items, tally in reads:
        report.add(items, tally, file_kind=kind)
    if strict:
        report.raise_if_serious(allow)
    return Case(
        name=name,
        files=paths,
        session=session,
        analysis=analysis,
        radiative_cases=MappingProxyType(radiative),
        thermal_model=thermal_model,
        report=report,
        products=products,
        parity=parity,
    )


def _property_environment(
    session: WorkbenchSession,
    radiative: Mapping[str, RadiativeCaseSpec],
    checks: DiagnosticCollector,
) -> None:
    """Give the geometry's opticals the rows of the case's property environment.

    A radiative case may name a property environment (``prop_env``), whose
    optical rows replace the default ones for its faces; one that names none
    uses the default rows.  Without a geometry there is nothing to change; with
    radiative cases of different ones, none is applied and the report says so.
    """
    for spec in radiative.values():
        if spec.unused_prop_env:
            checks.warning(
                "ERE_PROP_ENV_NOT_APPLIED",
                f"radiative case {spec.name} names the property environment "
                f"{spec.unused_prop_env} after its last CALCULATE: its results are made with "
                f"{spec.prop_env.strip() or 'the default optical rows'}, and so is the case",
                line=spec.line,
                source=spec.source or None,
            )
    default = "default"
    environments = {
        name.lower(): name
        for name in (spec.prop_env.strip() or default for spec in radiative.values())
    }
    named = sorted(environments.values())
    if environments.keys() <= {default} or session.geometry is None:
        return
    first = next(iter(radiative.values()))
    if len(named) > 1:
        checks.warning(
            "ERE_PROP_ENV_NOT_APPLIED",
            f"the radiative cases have the property environments {', '.join(named)}; one "
            "geometry cannot hold them all, and the default optical rows stay",
            line=first.line,
            source=first.source or None,
        )
        return
    found = session.select_property_environment(named[0])
    if found:
        checks.info(
            "ERE_PROP_ENV_APPLIED",
            f"property environment {named[0]}: {len(found)} optical(s) take its rows",
            line=first.line,
            source=first.source or None,
        )
    else:
        checks.warning(
            "ERE_PROP_ENV_NOT_APPLIED",
            f"property environment {named[0]}: no optical has a row for it; the default rows stay",
            line=first.line,
            source=first.source or None,
        )


def _kinds(paths: Sequence[Path]) -> list[str]:
    """The kind of each file by its suffix; the geometry file first, at most once."""
    if not paths:
        msg = "load_case needs the case's files"
        raise ValueError(msg)
    kinds = []
    for path in paths:
        kind = _KINDS.get(path.suffix.lower())
        if kind is None:
            msg = (
                f"{path.name}: not a geometry (.erg), radiative-case (.erk) or analysis-case "
                "(.ere) file"
            )
            raise ValueError(msg)
        kinds.append(kind)
    if kinds.count("erg") > 1 or ("erg" in kinds and kinds[0] != "erg"):
        msg = "the geometry file (.erg) is read first, and only one"
        raise ValueError(msg)
    return kinds


def _analysis(
    session: WorkbenchSession, name: str | None, radiative_case: str | None
) -> AnalysisCaseSpec | None:
    """The analysis case asked for, or the only one."""
    defined = list(session.analysis_cases)
    if name is not None:
        if name not in session.analysis_cases:
            listed = ", ".join(defined) or "none"
            msg = f"the files define no analysis case {name} (they define: {listed})"
            raise CaseSelectionError(msg)
        return session.analysis_case(name)
    if len(defined) == 1:
        return session.analysis_case(defined[0])
    if len(defined) > 1 and radiative_case is None:
        msg = f"the files define analysis cases {', '.join(defined)}; name the one wanted"
        raise CaseSelectionError(msg)
    return None


def _radiative(
    session: WorkbenchSession, analysis: AnalysisCaseSpec | None, name: str | None
) -> dict[str, RadiativeCaseSpec]:
    """The radiative cases of the analysis case, or the one asked for, or the only one."""
    names: list[str] = list(analysis.radiative_cases) if analysis is not None else []
    if name is not None and name not in names:
        if name not in session.radiative_cases:
            listed = ", ".join(session.radiative_cases) or "none"
            msg = f"the files define no radiative case {name} (they define: {listed})"
            raise CaseSelectionError(msg)
        names.append(name)
    if analysis is None and name is None:
        defined = list(session.radiative_cases)
        if len(defined) > 1:
            msg = f"the files define radiative cases {', '.join(defined)}; name the one wanted"
            raise CaseSelectionError(msg)
        names = defined
    return {item: session.radiative_case(item) for item in names if item in session.radiative_cases}


@lru_cache(maxsize=4)
def _table(with_geometry: bool, with_deck: bool) -> CoverageTable:
    """The rows of every file kind read."""
    rows = [*erk_rows(), *ere_rows()]
    if with_geometry:
        rows = [*erg_rows(), *rows]
    if with_deck:
        rows = [*rows, *deck_rows()]
    return CoverageTable(rows)
