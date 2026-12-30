"""What a radiative-case file defines, as frozen specifications.

A radiative case is an object with attributes: the case's procedures set some
of them over the defaults, later calls change only what they give, and a
single attribute can also be set on its own (``rc.TITLE = "..."``).  While a
file is read each case is a :class:`RadiativeCaseState`, an attribute store
with a version that every change moves on; :meth:`RadiativeCaseState.spec`
freezes it into a :class:`RadiativeCaseSpec` for the code that uses it.

Units are the file's: seconds, metres, degrees.  Every attribute keeps the
expression it came from and its place, and says whether it is a default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from ..lang.signatures import Reference
from .mission import DEFINE_MISSION, MISSION_DEFAULTS, MissionSpec

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from ..lang import ast
    from ..lang.signatures import Bound, Matrix

__all__ = [
    "CRITICALITIES",
    "AccuracySpec",
    "AttributeValue",
    "CalculationRequest",
    "GeometrySelection",
    "PropertySpec",
    "RadiativeCaseSpec",
    "RadiativeCaseState",
]

#: Face criticalities, in the order the accuracy settings list them.
CRITICALITIES = ("NORMAL", "CRITICAL", "NON_CRITICAL")

#: The defaults a radiative case starts from, by attribute key.  The heat-flux
#: ray counts of an enclosure case are in :data:`_ENCLOSURE_FLUX_RAYS`.
DEFAULTS: Mapping[str, Bound] = MappingProxyType(
    {
        "TITLE": "",
        "DESCRIPTION": "",
        "MISSION_TYPE": "ORBITAL",
        "PROP_ENV": "",
        "INIT_TIME": 0.0,
        "GEOMETRY": "Whole Model",
        "ENVIRONMENT": True,
        "ACCURACY.CONTROL_METHOD": "FIXED_RAYS",
        "ACCURACY.COUPLING_MIN_RAYS_NORMAL": 10_000,
        "ACCURACY.COUPLING_MIN_RAYS_CRITICAL": 100_000,
        "ACCURACY.COUPLING_MIN_RAYS_NON_CRITICAL": 1_000,
        "ACCURACY.HF_MIN_RAYS_NORMAL": 10_000,
        "ACCURACY.HF_MIN_RAYS_CRITICAL": 100_000,
        "ACCURACY.HF_MIN_RAYS_NON_CRITICAL": 1_000,
        "ACCURACY.RAY_DENSITY_NORMAL": 100_000,
        "ACCURACY.RAY_DENSITY_CRITICAL": 1_000_000,
        "ACCURACY.RAY_DENSITY_NON_CRITICAL": 10_000,
        "ACCURACY.LINE_ACCURACY_NORMAL": 0.03,
        "ACCURACY.LINE_ACCURACY_CRITICAL": 0.001,
        "ACCURACY.LINE_ACCURACY_NON_CRITICAL": 0.1,
        "ACCURACY.LINE_CONFIDENCE_NORMAL": 0.95,
        "ACCURACY.LINE_CONFIDENCE_CRITICAL": 0.95,
        "ACCURACY.LINE_CONFIDENCE_NON_CRITICAL": 0.95,
        "ACCURACY.RAY_TOTAL_CUTOFF": 0.005,
        "ACCURACY.SEED": 1000,
        "ACCURACY.EXTINCT": 0.001,
    }
)

#: Heat-flux rays per face of an enclosure case when none are given (the
#: emitter fluxes of directed emission need more than an orbit's fluxes).
_ENCLOSURE_FLUX_RAYS = MappingProxyType(
    {
        "ACCURACY.HF_MIN_RAYS_NORMAL": 1_000_000,
        "ACCURACY.HF_MIN_RAYS_CRITICAL": 10_000_000,
        "ACCURACY.HF_MIN_RAYS_NON_CRITICAL": 100_000,
    }
)


@dataclass(frozen=True, kw_only=True)
class AttributeValue:
    """One attribute as finally set: its value, where it came from, whether a default."""

    value: Bound
    expr: ast.Expr | None = None
    source: str = ""
    line: int = 0
    defaulted: bool = False


@dataclass(frozen=True)
class GeometrySelection:
    """The faces a case traces: the whole model, those in no cavity, or some cavities."""

    method: Literal["whole", "not_in_cavity", "cavities"] = "whole"
    cavities: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class AccuracySpec:
    """How many rays a case fires, and how its factors are cut and its rays ended."""

    control_method: str
    coupling_rays: Mapping[str, int]
    """Rays per face for view and exchange factors, by criticality."""
    flux_rays: Mapping[str, int]
    """Rays per face for heat fluxes, by criticality."""
    ray_density: Mapping[str, int]
    line_accuracy: Mapping[str, float]
    line_confidence: Mapping[str, float]
    ray_total_cutoff: float
    seed: int
    extinct: float

    def trace_passes(
        self, kind: Literal["coupling", "flux"], criticalities: Iterable[str]
    ) -> tuple[tuple[str, int], ...]:
        """Rays per face for each criticality present in the model, for FIXED_RAYS.

        One pass per criticality: the faces of each are traced with their own
        count.  Other control methods have no fixed count and raise.
        """
        if self.control_method != "FIXED_RAYS":
            msg = f"{self.control_method} fixes no ray count per face"
            raise ValueError(msg)
        table = self.coupling_rays if kind == "coupling" else self.flux_rays
        present = {criticality.upper() for criticality in criticalities}
        return tuple((c, table[c]) for c in CRITICALITIES if c in present)


@dataclass(frozen=True, kw_only=True)
class CalculationRequest:
    """One CALCULATE, or a run of them that differ only in the position."""

    calc_types: tuple[str, ...]
    positions: tuple[int, ...]
    """Orbit positions asked for, counted from one, in the order asked."""
    eclipse_check: bool = True
    validation: bool = False
    version: int = 0
    """The case's attribute version when the calculations were asked for."""
    source: str = ""
    line: int = 0
    calls: int = 1


@dataclass(frozen=True, kw_only=True)
class PropertySpec:
    """``DEFINE_PROPERTY``: a table over time, temperature or another variable."""

    name: str
    dependence: str
    data: Matrix
    interpolation: str = "linear"
    period: float | None = None
    description: str = ""
    source: str = ""
    line: int = 0


@dataclass(frozen=True, kw_only=True)
class RadiativeCaseSpec:
    """A radiative case as its file left it."""

    name: str
    title: str
    description: str
    mission_type: Literal["orbital", "surface", "enclosure"]
    selection: GeometrySelection
    environment: bool
    prop_env: str
    """The property environment of its last CALCULATE: one named since is not used."""
    init_time: float
    configuration: str | None
    attributes: Mapping[str, AttributeValue]
    """Every attribute, given or defaulted, by key (``TITLE``, ``ACCURACY.SEED``)."""
    accuracy: AccuracySpec
    calculations: tuple[CalculationRequest, ...]
    mission: MissionSpec | None = None
    """The mission, when DEFINE_MISSION (or a mission attribute) set one; only an orbital case has
    one, whatever its DEFINE_MISSION gives."""
    source: str = ""
    line: int = 0
    unused_prop_env: str = ""
    """The property environment named after the last CALCULATE, when it is another."""


@dataclass
class RadiativeCaseState:
    """A radiative case while its file is read: an attribute store over the defaults."""

    name: str
    source: str = ""
    line: int = 0
    attributes: dict[str, AttributeValue] = field(default_factory=dict)
    version: int = 0
    """Moves on with every attribute set."""
    calculations: list[CalculationRequest] = field(default_factory=list)
    mission_defined: bool = False
    """DEFINE_MISSION, or a mission attribute, has created the case's mission."""
    tables: dict[str, PropertySpec] = field(default_factory=dict)
    """The property tables the mission names, as they were when it named them."""
    frozen_mission: MissionSpec | None = None
    """The mission as the calculations saw it, once it changed after one."""
    calculated_prop_env: str | None = None
    """The property environment of the last CALCULATE; None before the first."""

    def set(self, key: str, value: Bound, *, expr: ast.Expr | None, source: str, line: int) -> None:
        """Set one attribute, as given in the file."""
        self.attributes[key] = AttributeValue(value=value, expr=expr, source=source, line=line)
        self.version += 1

    def get(self, key: str) -> AttributeValue | None:
        """An attribute as given, else its default; None when it has neither."""
        given = self.attributes.get(key)
        if given is not None:
            return given
        default = self.default(key)
        return None if default is None else AttributeValue(value=default, defaulted=True)

    def default(self, key: str) -> Bound | None:
        """The default of *key* for this case; None when it has none."""
        if key in _ENCLOSURE_FLUX_RAYS and self._mission_type() == "ENCLOSURE":
            return _ENCLOSURE_FLUX_RAYS[key]
        return DEFAULTS.get(key)

    def calculate(self, request: CalculationRequest) -> None:
        """Record a CALCULATE, folding it into the previous one when only the position differs."""
        self.calculated_prop_env = str(self._value("PROP_ENV"))
        if self.calculations:
            last = self.calculations[-1]
            if (last.calc_types, last.eclipse_check, last.validation, last.version) == (
                request.calc_types,
                request.eclipse_check,
                request.validation,
                request.version,
            ):
                self.calculations[-1] = CalculationRequest(
                    calc_types=last.calc_types,
                    positions=last.positions + request.positions,
                    eclipse_check=last.eclipse_check,
                    validation=last.validation,
                    version=last.version,
                    source=last.source,
                    line=last.line,
                    calls=last.calls + request.calls,
                )
                return
        self.calculations.append(request)

    def spec(self) -> RadiativeCaseSpec:
        """The case frozen as it stands."""
        keys = set(DEFAULTS) | set(self.attributes)
        attributes = {key: found for key in sorted(keys) if (found := self.get(key)) is not None}
        geometry = str(self._value("GEOMETRY"))
        chosen: tuple[object, ...] = ()
        if geometry == "Single Cavity":
            chosen = (self._value("CAVITY"),)
        elif geometry == "Multiple Cavities":
            listed = self._value("CAVITIES")
            chosen = listed if isinstance(listed, tuple) else ()
        names = tuple(item.name for item in chosen if isinstance(item, Reference))
        method = {
            "Not in Cavity": "not_in_cavity",
            "Single Cavity": "cavities",
            "Multiple Cavities": "cavities",
        }.get(geometry, "whole")
        configuration = self._value("CONFIGURATION")
        named = str(self._value("PROP_ENV"))
        prop_env = named if self.calculated_prop_env is None else self.calculated_prop_env
        return RadiativeCaseSpec(
            name=self.name,
            title=str(self._value("TITLE")),
            description=str(self._value("DESCRIPTION")),
            mission_type=_MISSION_TYPES[self._mission_type()],
            selection=GeometrySelection(
                method=_SELECTIONS[method], cavities=names if method == "cavities" else ()
            ),
            environment=bool(self._value("ENVIRONMENT")),
            prop_env=prop_env,
            init_time=_real(self._value("INIT_TIME")),
            configuration=configuration.name if isinstance(configuration, Reference) else None,
            attributes=MappingProxyType(attributes),
            accuracy=self._accuracy(),
            calculations=tuple(self.calculations),
            mission=(self.frozen_mission or self.given_mission())
            if self._mission_type() == "ORBITAL"
            else None,
            source=self.source,
            line=self.line,
            unused_prop_env=named if named != prop_env else "",
        )

    def given_mission(self) -> MissionSpec | None:
        """The mission as given so far, whatever the type of the case; None before it is."""
        if not self.mission_defined:
            return None
        attributes: dict[str, AttributeValue] = {}
        for param in DEFINE_MISSION.params[1:]:
            given = self.attributes.get(f"MISSION.{param.name.upper()}")
            if given is not None:
                attributes[param.name] = given
            elif param.name in MISSION_DEFAULTS:
                attributes[param.name] = AttributeValue(
                    value=MISSION_DEFAULTS[param.name], defaulted=True
                )
        return MissionSpec(
            attributes=MappingProxyType(attributes),
            tables=MappingProxyType(dict(self.tables)),
            case_init_time=_real(self._value("INIT_TIME")),
        )

    def _value(self, key: str) -> Bound | None:
        found = self.get(key)
        return None if found is None else found.value

    def _mission_type(self) -> str:
        return str(self._value("MISSION_TYPE")).upper()

    def _accuracy(self) -> AccuracySpec:
        def by_criticality(stem: str) -> dict[str, float]:
            return {c: _real(self._value(f"ACCURACY.{stem}_{c}")) for c in CRITICALITIES}

        def counts(stem: str) -> dict[str, int]:
            return {c: int(value) for c, value in by_criticality(stem).items()}

        return AccuracySpec(
            control_method=str(self._value("ACCURACY.CONTROL_METHOD")),
            coupling_rays=MappingProxyType(counts("COUPLING_MIN_RAYS")),
            flux_rays=MappingProxyType(counts("HF_MIN_RAYS")),
            ray_density=MappingProxyType(counts("RAY_DENSITY")),
            line_accuracy=MappingProxyType(by_criticality("LINE_ACCURACY")),
            line_confidence=MappingProxyType(by_criticality("LINE_CONFIDENCE")),
            ray_total_cutoff=_real(self._value("ACCURACY.RAY_TOTAL_CUTOFF")),
            seed=int(_real(self._value("ACCURACY.SEED"))),
            extinct=_real(self._value("ACCURACY.EXTINCT")),
        )


_MISSION_TYPES: dict[str, Literal["orbital", "surface", "enclosure"]] = {
    "ORBITAL": "orbital",
    "SURFACE": "surface",
    "ENCLOSURE": "enclosure",
}

_SELECTIONS: dict[str, Literal["whole", "not_in_cavity", "cavities"]] = {
    "whole": "whole",
    "not_in_cavity": "not_in_cavity",
    "cavities": "cavities",
}


def _real(value: Bound | None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"expected a number, got {value!r}"
        raise TypeError(msg)
    return float(value)
