"""What an analysis-case file defines, as frozen specifications.

An analysis case is an object with attributes, as a radiative case is: its
procedures set some of them over the defaults, later calls change only what
they give, and one attribute can be set on its own (``ac.TITLE = "..."``).
While a file is read each case is an :class:`AnalysisCaseState`, an attribute
store with a version that every change moves on; the files it names are
looked up when the read ends, and :meth:`AnalysisCaseState.spec` freezes it
into an :class:`AnalysisCaseSpec`.

What a file asks the source tool to *do* with a case -- run the analysis,
write a template, copy a file -- is recorded as a :class:`RecordedAction`,
never done.  ``GENERATE_ANALYSIS_FILE`` sets the case's generation options,
which are attributes too (``GENERATE.REF_MF``), and records that the file was
asked for; :class:`GenerationOptions` holds them with the environment
temperature in kelvin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..lang.signatures import Reference
from .specs import AttributeValue

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from ..lang import ast
    from ..lang.signatures import Bound
    from .specs import PropertySpec

__all__ = [
    "ANALYSIS_DEFAULTS",
    "CASE_TYPES",
    "GENERATION_DEFAULTS",
    "HF_TYPES",
    "SELECTION_DEFAULTS",
    "AnalysisCaseSpec",
    "AnalysisCaseState",
    "CaseFile",
    "CaseFiles",
    "ConditionRecord",
    "EnvironmentTable",
    "GenerationOptions",
    "GenerationRequest",
    "HfMultiplier",
    "ParameterValue",
    "RecordedAction",
    "Selections",
]

#: The kinds of analysis case, in the spelling the language uses.
CASE_TYPES = (
    "No Radiative Case",
    "Single Radiative Case",
    "Chained Radiative Cases",
    "Multiple Radiative Cases",
    "Wavelength Dependent",
)

#: The defaults an analysis case starts from, by attribute key.  The case type
#: has none: when it is not given it follows from the other attributes.
ANALYSIS_DEFAULTS: Mapping[str, Bound] = MappingProxyType(
    {
        "TITLE": "",
        "DESCRIPTION": "",
        "SOLVER": "ESATAN",
        "THERMAL_MODEL": "",
        "INITIAL_CONDITION_TIME": 0.0,
    }
)

#: The generation options a case starts from, by attribute key.  ``results``
#: has none (the file then holds nodes only); the title, the node numbers, the
#: heat-flux type and the ACD contents depend on the case and its model (see
#: :meth:`AnalysisCaseState.default`), and the values here are those of a model
#: whose nodes stay below 99998.
GENERATION_DEFAULTS: Mapping[str, Bound] = MappingProxyType(
    {
        "GENERATE.TITLE": "",
        "GENERATE.SEGMENTS": False,
        "GENERATE.ACD_FILE": True,
        "GENERATE.REF_AVERAGED": True,
        "GENERATE.REF_CYCLIC": True,
        "GENERATE.REF_MINIMUM": 0.0,
        "GENERATE.REF_DEVIATION": 0.005,
        "GENERATE.REF_MF": 1.0,
        "GENERATE.HF_AVERAGED": True,
        "GENERATE.HF_CYCLIC": True,
        "GENERATE.HF_DEVIATION": 0.005,
        "GENERATE.HF_MF": 1.0,
        "GENERATE.VF_MINIMUM": 0.0,
        "GENERATE.AREA_MF": 1.0,
        "GENERATE.ENVIRONMENT_COORDINATES": (0.0, 0.0, 0.0),
        "GENERATE.ENVIRONMENT": 99999,
        "GENERATE.ENVIRONMENT_TEMPERATURE": -270.0,
        "GENERATE.INACTIVE": 99998,
        "GENERATE.DYSTOR": 0,
    }
)

#: ``TABS`` of a model whose temperatures are in degrees Celsius (the default).
_CELSIUS_TABS = 273.15

#: The heat-flux types, in the spelling the language uses.
HF_TYPES = ("S,A,P", "S+A+P", "S+A,P", "S+A", "S", "A", "P", "E")

#: The kinds of definition an analysis case selects, and whether each applies
#: to a case that says nothing about it: boundary conditions and capacitance
#: overrides only when selected, contact zones and user conductors unless excluded.
SELECTION_DEFAULTS: Mapping[str, bool] = MappingProxyType(
    {
        "BOUNDARY_CONDITION": False,
        "CAPACITANCE_OVERRIDE": False,
        "CONTACT_ZONE": True,
        "CONDUCTOR": True,
    }
)


@dataclass(frozen=True, kw_only=True)
class CaseFile:
    """One file (or folder) an analysis case names, as written and as found."""

    role: str
    """What the case uses it for: ``template_file``, ``analysis_file``, ..."""
    written: str
    """The path as the case file writes it."""
    path: Path | None
    """Where it is, or where it would be; None when it cannot be placed."""
    exists: bool
    relocated: bool = False
    """Found under another root than the one written (see the reader's *relocate_includes*)."""
    source: str = ""
    line: int = 0


@dataclass(frozen=True, kw_only=True)
class CaseFiles:
    """The files of an analysis case, looked up when its file was read."""

    working_directory: CaseFile | None
    """None: not given, so the source tool's own folder for the case, which is not looked up."""
    template: CaseFile | None
    analysis: CaseFile | None
    """The analysis file the source tool writes; it exists only once it has been generated."""
    global_file: CaseFile | None = None
    user_files: tuple[CaseFile, ...] = ()
    link_libs: tuple[CaseFile, ...] = ()
    fluid_property_lib: CaseFile | None = None
    initial_condition: CaseFile | None = None
    initial_condition_time: float = 0.0
    deprecated: tuple[CaseFile, ...] = ()
    """``elemuser_file``, ``usrlib_file``, ``usrnod_file``, when given."""

    def missing_inputs(self) -> tuple[CaseFile, ...]:
        """The files the case reads that are not found (the analysis file is an output)."""
        inputs = [
            self.template,
            self.global_file,
            *self.user_files,
            *self.link_libs,
            self.fluid_property_lib,
            self.initial_condition,
            *self.deprecated,
        ]
        return tuple(item for item in inputs if item is not None and not item.exists)


@dataclass(frozen=True, kw_only=True)
class RecordedAction:
    """A procedure that asks the source tool to do something, recorded and not done."""

    procedure: str
    arguments: Mapping[str, Bound]
    """By parameter name, as bound; the analysis case and status variable left out."""
    analysis_case: str | None
    version: int = 0
    """The analysis case's attribute version when it was asked for."""
    source: str = ""
    line: int = 0


#: What a property holds: its dependence, rows, interpolation and period.
type PropertyTable = tuple[str, list[tuple[float, float]], str, float | None]


@dataclass(frozen=True, kw_only=True)
class EnvironmentTable:
    """An environment temperature that follows a time property, in kelvin."""

    property: str
    """The PROPERTY it comes from."""
    times: tuple[float, ...]
    """Seconds, as the property gives them."""
    kelvin: tuple[float, ...]
    interpolation: str = "linear"
    period: float | None = None
    """The period of a cyclic property; None for a property over time."""


@dataclass(frozen=True, kw_only=True)
class GenerationRequest:
    """One ``GENERATE_ANALYSIS_FILE`` call: the case's version, and whether it wrote a file."""

    version: int
    writes_file: bool
    """False for ``save_only = TRUE``, which only stores the options."""
    source: str = ""
    line: int = 0


@dataclass(frozen=True, kw_only=True)
class GenerationOptions:
    """What the analysis file of a case is to hold, as ``GENERATE_ANALYSIS_FILE`` set it.

    Temperatures are in kelvin: the environment temperature is written into
    the analysis file as the case gives it, in the template's unit, so its
    kelvin value is the written one plus the template's ``TABS``
    (:attr:`tabs`).
    """

    results: tuple[str, ...]
    """``GL``, ``HF`` or ``TRANS_HF``, ``REF``, ``TRANS_REF`` or ``VF``; empty when not given."""
    title: str
    segments: bool
    acd_file: bool
    acd_file_contents: tuple[str, ...]
    ref_averaged: bool
    ref_cyclic: bool
    ref_minimum: float
    ref_deviation: float
    ref_mf: float
    hf_type: str
    hf_averaged: bool
    hf_cyclic: bool
    hf_deviation: float
    hf_mf: float
    vf_minimum: float
    area_mf: float
    environment_node: int
    environment_coordinates: tuple[float, float, float]
    environment_temperature: float | EnvironmentTable | None
    """Kelvin, or a table in kelvin; None when the property could not be read (reported)."""
    environment_temperature_written: float | str
    """The value in the template's unit, or the PROPERTY's name, as the case gives it."""
    inactive_node: int
    dystor: int
    tabs: float
    """The template's ``TABS`` the kelvin values were made with."""
    tabs_given: bool
    """False when the template does not set ``TABS`` (or was not found): the default 273.15."""
    requests: tuple[GenerationRequest, ...]
    """The calls that set these options, in order."""

    @property
    def writes_file(self) -> bool:
        """Some call asked for the analysis file to be written."""
        return any(request.writes_file for request in self.requests)


@dataclass(frozen=True, kw_only=True)
class ConditionRecord:
    """A definition an analysis case may select: a boundary condition, an override, ...

    Kept with its arguments as bound; not applied here.
    """

    name: str
    kind: str
    """``BOUNDARY_CONDITION``, ``CAPACITANCE_OVERRIDE``, ``CONTACT_ZONE`` or ``CONDUCTOR``."""
    function: str
    """The procedure that defined it (``TEMPERATURE``, ``DEFINE_CAPACITANCE_OVERRIDE``, ...)."""
    arguments: Mapping[str, Bound]
    origin: str
    """``geometry`` when the geometry file defined it, ``case`` when a case file did."""
    source: str = ""
    line: int = 0


@dataclass(frozen=True, kw_only=True)
class HfMultiplier:
    """``SET_HF_MULTIPLIER``: a factor on some heat-flux types over a reference."""

    reference: str
    hf_types: str
    value: float
    source: str = ""
    line: int = 0


@dataclass(frozen=True, kw_only=True)
class ParameterValue:
    """``SET_REAL_PARAMETER_VALUE`` / ``SET_INTEGER_PARAMETER_VALUE``: a variable's case value."""

    variable: str
    kind: str
    """``REAL`` or ``INTEGER``."""
    value: float | int
    dynamic: bool = False
    """The solution may change it (user logic, a parameter case)."""
    source: str = ""
    line: int = 0


@dataclass(frozen=True, kw_only=True)
class Selections:
    """What an analysis case takes of the definitions the model holds.

    Boundary conditions and capacitance overrides apply only when the case
    selects them; contact zones and user conductors apply unless it excludes
    them (:data:`SELECTION_DEFAULTS`).
    """

    boundary_conditions: tuple[str, ...] = ()
    """Selected, in the order they were selected.  What each one is for the case:
    :meth:`~.session.WorkbenchSession.condition` with the case's name."""
    capacitance_overrides: tuple[str, ...] = ()
    contact_zones_excluded: tuple[str, ...] = ()
    user_conductors_excluded: tuple[str, ...] = ()
    hf_multipliers: tuple[HfMultiplier, ...] = ()
    parameter_values: Mapping[str, ParameterValue] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def applies(self, kind: str, name: str) -> bool:
        """Whether the definition *name* of *kind* applies to the case."""
        if kind == "BOUNDARY_CONDITION":
            return name in self.boundary_conditions
        if kind == "CAPACITANCE_OVERRIDE":
            return name in self.capacitance_overrides
        if kind == "CONTACT_ZONE":
            return name not in self.contact_zones_excluded
        if kind == "CONDUCTOR":
            return name not in self.user_conductors_excluded
        msg = f"{kind} is not a kind an analysis case selects"
        raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class AnalysisCaseSpec:
    """An analysis case as its files left it."""

    name: str
    title: str
    description: str
    solver: str
    case_type: str
    """One of :data:`CASE_TYPES`."""
    case_type_given: bool
    """False when the type followed from the other attributes."""
    radiative_cases: tuple[str, ...]
    """The radiative case, or the radiative cases, whose results the case uses."""
    cycles: tuple[int, ...]
    end_point_results: tuple[bool, ...]
    waveband_limits: tuple[float, ...]
    thermal_model: str
    files: CaseFiles
    generation: GenerationOptions | None
    """None when no ``GENERATE_ANALYSIS_FILE`` named the case."""
    selections: Selections
    attributes: Mapping[str, AttributeValue]
    """Every attribute, given or defaulted, by key (``TITLE``, ``GENERATE.REF_MF``)."""
    actions: tuple[RecordedAction, ...]
    source: str = ""
    line: int = 0


@dataclass
class AnalysisCaseState:
    """An analysis case while its files are read: an attribute store over the defaults."""

    name: str
    source: str = ""
    line: int = 0
    attributes: dict[str, AttributeValue] = field(default_factory=dict)
    version: int = 0
    """Moves on with every attribute set."""
    actions: list[RecordedAction] = field(default_factory=list)
    files: CaseFiles | None = None
    """Set when a file that defines or changes the case has been read."""
    generations: list[GenerationRequest] = field(default_factory=list)
    enclosure: bool = False
    """The case's one radiative case is an enclosure case (its heat flux defaults to ``E``)."""
    tabs: float = _CELSIUS_TABS
    """The template's ``TABS``, once the template has been looked at."""
    tabs_given: bool = False
    environment_property: tuple[str, PropertyTable | None] | None = None
    """The property given as the environment temperature, and what it held, when the case's file
    was last written."""
    environment_table: EnvironmentTable | None = None
    """The environment temperature's table, once its property has been read."""
    model: str = ""
    """The model the case belongs to (its title defaults to ``<model>_<case>``)."""
    highest_node: int | None = None
    """The highest node number of the model's geometry, when it was read."""
    selected: dict[str, dict[str, bool]] = field(default_factory=dict)
    """By kind, the definitions the case said something about: name -> applies."""
    written_conditions: dict[str, ConditionRecord] = field(default_factory=dict)
    """The boundary conditions and overrides selected when the case's file was last written, as
    they were defined then."""
    written_properties: dict[str, PropertySpec] = field(default_factory=dict)
    """The properties of a case file those conditions name, as they were defined then."""
    hf_multipliers: list[HfMultiplier] = field(default_factory=list)
    parameters: dict[str, ParameterValue] = field(default_factory=dict)

    def select(self, kind: str, name: str, *, applies: bool) -> None:
        """Apply the definition *name* of *kind* to the case, or remove it."""
        chosen = self.selected.setdefault(kind, {})
        chosen.pop(name, None)
        chosen[name] = applies
        self.version += 1

    def add_multiplier(self, multiplier: HfMultiplier | None) -> None:
        """Add a heat-flux multiplier; None clears them all."""
        if multiplier is None:
            self.hf_multipliers.clear()
        else:
            self.hf_multipliers.append(multiplier)
        self.version += 1

    def set_parameter(self, variable: str, value: ParameterValue | None) -> None:
        """Give a variable its case value; None takes it back to the model's."""
        if value is None:
            self.parameters.pop(variable, None)
        else:
            self.parameters[variable] = value
        self.version += 1

    def selections(self) -> Selections:
        """The case's selections as they stand.

        A deprecated ``hf_mf`` other than one is a heat-flux multiplier of its
        own, on the whole model and the case's heat-flux types, as the source
        tool stores it.
        """

        def chosen(kind: str, *, applies: bool) -> tuple[str, ...]:
            names = self.selected.get(kind, {})
            return tuple(name for name, value in names.items() if value is applies)

        multipliers = list(self.hf_multipliers)
        given = self.attributes.get("GENERATE.HF_MF")
        if given is not None and isinstance(given.value, float) and given.value != 1.0:
            multipliers.append(
                HfMultiplier(
                    reference=self.model or self.name,
                    hf_types=str(self.value("GENERATE.HF_TYPE")),
                    value=given.value,
                    source=given.source,
                    line=given.line,
                )
            )
        return Selections(
            boundary_conditions=chosen("BOUNDARY_CONDITION", applies=True),
            capacitance_overrides=chosen("CAPACITANCE_OVERRIDE", applies=True),
            contact_zones_excluded=chosen("CONTACT_ZONE", applies=False),
            user_conductors_excluded=chosen("CONDUCTOR", applies=False),
            hf_multipliers=tuple(multipliers),
            parameter_values=MappingProxyType(dict(self.parameters)),
        )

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
        derived = {
            "GENERATE.HF_TYPE": self._hf_type,
            "GENERATE.ACD_FILE_CONTENTS": self._acd_contents,
            "GENERATE.TITLE": self._title,
            "GENERATE.INACTIVE": self._inactive,
            "GENERATE.ENVIRONMENT": self._environment,
        }.get(key)
        if derived is not None:
            return derived()
        if key in ANALYSIS_DEFAULTS:
            return ANALYSIS_DEFAULTS[key]
        return GENERATION_DEFAULTS.get(key)

    def _hf_type(self) -> Bound:
        if self.value("SOLVER") == "SINDA-G":
            return "S+A+P"
        return "E" if self.enclosure else "S,A,P"

    def _acd_contents(self) -> Bound:
        none = self.case_type()[0] == "No Radiative Case"
        return ("None",) if none else ("RadiativeResults",)

    def _title(self) -> Bound:
        return f"{self.model}_{self.name}" if self.model else self.name

    def _inactive(self) -> Bound:
        # Above the model's own numbers: the highest plus one, 99998 at least.
        highest = self.highest_node
        return 99998 if highest is None else max(99998, highest + 1)

    def _environment(self) -> Bound:
        # The next one after the default inactive node, whether or not the case
        # gives its own: an inactive node given alone leaves the environment where it was.
        inactive = self._inactive()
        return inactive + 1 if isinstance(inactive, int) else 99999

    def value(self, key: str) -> Bound | None:
        """The value of one attribute, given or defaulted; None when it has neither."""
        found = self.get(key)
        return None if found is None else found.value

    def record(self, action: RecordedAction) -> None:
        """Record what the file asks to be done with the case."""
        self.actions.append(action)

    def case_type(self) -> tuple[str, bool]:
        """The case type, and whether it was given rather than worked out.

        When it is not given it follows from what is: a waveband array makes a
        wavelength-dependent case, cycles a chained one, a list of radiative
        cases a multiple one, one radiative case a single one, none a case
        without radiative results.
        """
        given = self.value("ANALYSIS_CASE_TYPE")
        if isinstance(given, str):
            return given, True
        if self.get("RADIATIVE_CASES") is not None:
            if self.get("WAVEBANDARRAY") is not None:
                return "Wavelength Dependent", False
            if self.get("CYCLES") is not None:
                return "Chained Radiative Cases", False
            return "Multiple Radiative Cases", False
        if self.get("RADIATIVE_CASE") is not None:
            return "Single Radiative Case", False
        return "No Radiative Case", False

    def radiative_case_names(self) -> tuple[str, ...]:
        """The radiative cases the case's type uses, by name, in the order given."""
        case_type, _ = self.case_type()
        if case_type == "No Radiative Case":
            return ()
        if case_type == "Single Radiative Case":
            single = self.value("RADIATIVE_CASE")
            return (single.name,) if isinstance(single, Reference) else ()
        listed = self.value("RADIATIVE_CASES")
        items = listed if isinstance(listed, tuple) else ()
        return tuple(item.name for item in items if isinstance(item, Reference))

    def environment_written(self) -> float | str:
        """The environment temperature as the case gives it: a value, or a PROPERTY's name."""
        value = self.value("GENERATE.ENVIRONMENT_TEMPERATURE")
        if isinstance(value, Reference):
            return value.name
        return float(value) if isinstance(value, int | float) else -270.0

    def generation_options(self) -> GenerationOptions | None:
        """The generation options as they stand; None when the case was never generated."""
        if not self.generations:
            return None

        def flag(key: str) -> bool:
            return bool(self.value(f"GENERATE.{key}"))

        def real(key: str) -> float:
            value = self.value(f"GENERATE.{key}")
            return float(value) if isinstance(value, int | float) else 0.0

        def whole(key: str) -> int:
            value = self.value(f"GENERATE.{key}")
            return value if isinstance(value, int) and not isinstance(value, bool) else 0

        def listed(key: str) -> tuple[str, ...]:
            value = self.value(f"GENERATE.{key}")
            if isinstance(value, str):
                return tuple(part.strip() for part in value.split(",") if part.strip())
            items = value if isinstance(value, tuple) else ()
            return tuple(item for item in items if isinstance(item, str))

        written = self.environment_written()
        temperature: float | EnvironmentTable | None = (
            self.environment_table if isinstance(written, str) else written + self.tabs
        )
        point = _floats(self.value("GENERATE.ENVIRONMENT_COORDINATES")) or (0.0, 0.0, 0.0)
        return GenerationOptions(
            results=listed("RESULTS"),
            title=str(self.value("GENERATE.TITLE")),
            segments=flag("SEGMENTS"),
            acd_file=flag("ACD_FILE"),
            acd_file_contents=listed("ACD_FILE_CONTENTS"),
            ref_averaged=flag("REF_AVERAGED") or real("REF_DEVIATION") > 0.0,
            ref_cyclic=flag("REF_CYCLIC"),
            ref_minimum=real("REF_MINIMUM"),
            ref_deviation=real("REF_DEVIATION"),
            ref_mf=real("REF_MF"),
            hf_type=str(self.value("GENERATE.HF_TYPE")),
            # Stored as given, but the file holds the averages either way.
            hf_averaged=True,
            hf_cyclic=flag("HF_CYCLIC"),
            hf_deviation=real("HF_DEVIATION"),
            hf_mf=real("HF_MF"),
            vf_minimum=real("VF_MINIMUM"),
            area_mf=real("AREA_MF"),
            environment_node=whole("ENVIRONMENT"),
            environment_coordinates=(point[0], point[1], point[2]),
            environment_temperature=temperature,
            environment_temperature_written=written,
            inactive_node=whole("INACTIVE"),
            dystor=whole("DYSTOR"),
            tabs=self.tabs,
            tabs_given=self.tabs_given,
            requests=tuple(self.generations),
        )

    def spec(self) -> AnalysisCaseSpec:
        """The case frozen as it stands."""
        keys = set(ANALYSIS_DEFAULTS) | set(self.attributes)
        if self.generations:
            keys |= {*GENERATION_DEFAULTS, "GENERATE.HF_TYPE", "GENERATE.ACD_FILE_CONTENTS"}
        attributes = {key: found for key in sorted(keys) if (found := self.get(key)) is not None}
        case_type, given = self.case_type()
        files = self.files or CaseFiles(working_directory=None, template=None, analysis=None)
        return AnalysisCaseSpec(
            name=self.name,
            title=str(self.value("TITLE")),
            description=str(self.value("DESCRIPTION")),
            solver=str(self.value("SOLVER")),
            case_type=case_type,
            case_type_given=given,
            radiative_cases=self.radiative_case_names(),
            cycles=_ints(self.value("CYCLES")),
            end_point_results=_bools(self.value("END_POINT_RESULTS")),
            waveband_limits=_floats(self.value("WAVEBANDARRAY")),
            thermal_model=str(self.value("THERMAL_MODEL")),
            files=files,
            generation=self.generation_options(),
            selections=self.selections(),
            attributes=MappingProxyType(attributes),
            actions=tuple(self.actions),
            source=self.source,
            line=self.line,
        )


def _ints(value: Bound | None) -> tuple[int, ...]:
    items = value if isinstance(value, tuple) else ()
    return tuple(item for item in items if isinstance(item, int) and not isinstance(item, bool))


def _bools(value: Bound | None) -> tuple[bool, ...]:
    items = value if isinstance(value, tuple) else ()
    return tuple(item for item in items if isinstance(item, bool))


def _floats(value: Bound | None) -> tuple[float, ...]:
    items = value if isinstance(value, tuple) else ()
    return tuple(float(item) for item in items if isinstance(item, float))
