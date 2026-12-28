"""Statements the reader understands but does not apply to the model yet.

Each one is kept as a frozen record with its arguments, the file and the line
it came from, so that applying a kind later is a change to that kind's
``apply`` function and not to the parsing.  Until then every kind that occurs
is reported once, with its count, as ``ERG_NOT_IMPLEMENTED``.

The records hold what the file says, evaluated where it can be: a number, a
string, a point, or -- for an argument that names a geometry, a property or
another object -- that name as written.  Names are not followed through a later
``RENAME``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ..lang.diagnostics import DiagnosticCollector
    from ..lang.evaluate import Value

__all__ = [
    "BOUNDARY_CONDITIONS",
    "CAPACITANCE_OVERRIDES",
    "CONTACT_ZONES",
    "DEFERRED_CALLS",
    "PROPERTY_TABLES",
    "USER_CONDUCTORS",
    "BoundaryCondition",
    "CapacitanceOverride",
    "ConductiveInterface",
    "ContactZone",
    "Deferred",
    "DeferredStatement",
    "FaceAttributes",
    "GeometryReferenceGroup",
    "KeepInsideCut",
    "NonGeometricNode",
    "PropertyTable",
    "SideLabel",
    "SolidPrimitive",
    "ThroughThickness",
    "UserConductor",
]

#: Assigned calls that define a contact zone between two surfaces.
CONTACT_ZONES = frozenset({"DEFINE_CONTACT_ZONE"})

#: Assigned calls that define a conductor the user wrote between two references.
USER_CONDUCTORS = frozenset({"CONDUCTIVE_CONDUCTOR", "RADIATIVE_CONDUCTOR"})

#: Assigned calls that set a load or a temperature on a reference.
BOUNDARY_CONDITIONS = frozenset(
    {
        "TOTAL_AREA_HEAT_LOAD",
        "TOTAL_VOLUME_HEAT_LOAD",
        "HEAT_LOAD_PER_FACE",
        "HEAT_LOAD_PER_UNIT_AREA",
        "HEAT_LOAD_PER_UNIT_VOLUME",
        "HEAT_LOAD_PER_VOLUME",
        "TEMPERATURE",
        "INITIAL_TEMPERATURE",
    }
)

#: Assigned calls that define a property table.
PROPERTY_TABLES = frozenset({"DEFINE_PROPERTY"})

#: Assigned calls that replace the capacitance of some elements.
CAPACITANCE_OVERRIDES = frozenset({"DEFINE_CAPACITANCE_OVERRIDE"})

#: Every assigned call that becomes a record.
DEFERRED_CALLS = (
    CONTACT_ZONES | USER_CONDUCTORS | BOUNDARY_CONDITIONS | PROPERTY_TABLES | CAPACITANCE_OVERRIDES
)


@dataclass(frozen=True, kw_only=True)
class DeferredStatement:
    """What every record keeps.

    ``name`` is the symbol the statement defines, or the geometry it is about;
    ``function`` is the call, or the construct, that produced it.
    """

    name: str
    function: str
    arguments: Mapping[str, Value]
    source: str
    line: int


@dataclass(frozen=True, kw_only=True)
class ConductiveInterface(DeferredStatement):
    """``DEFINE_CONDUCTIVE_INTERFACE``: conductors along an edge two primitives share."""

    primitive_a: str
    primitive_b: str


@dataclass(frozen=True, kw_only=True)
class ContactZone(DeferredStatement):
    """``DEFINE_CONTACT_ZONE``: conductance between two surfaces facing each other."""

    source_reference: str
    destination_reference: str


@dataclass(frozen=True, kw_only=True)
class UserConductor(DeferredStatement):
    """A conductor written by the user between two references."""

    source_reference: str
    destination_reference: str


@dataclass(frozen=True, kw_only=True)
class BoundaryCondition(DeferredStatement):
    """A heat load or a temperature on a reference; ``function`` says which."""

    reference: str


@dataclass(frozen=True, kw_only=True)
class CapacitanceOverride(DeferredStatement):
    """``DEFINE_CAPACITANCE_OVERRIDE``: a capacitance spread over some elements.

    An analysis case applies it only when it selects it.
    """

    elements: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class GeometryReferenceGroup(DeferredStatement):
    """``GROUP g = {...};``: a named set of geometry references."""

    members: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class FaceAttributes(DeferredStatement):
    """``DEFINE_GEOMETRY_ATTRIBUTES`` on a selection of faces, solid surfaces or volumes."""

    selection: str


@dataclass(frozen=True, kw_only=True)
class ThroughThickness(DeferredStatement):
    """A shell's through-thickness settings (``through_cond``, ``conductance``, ``emittance``)."""


@dataclass(frozen=True, kw_only=True)
class PropertyTable(DeferredStatement):
    """``DEFINE_PROPERTY``: a property given as a table over ``dependence``."""


@dataclass(frozen=True, kw_only=True)
class SideLabel(DeferredStatement):
    """The ``label``, ``model`` and ``criticality`` of one side of a shell."""

    side: int


@dataclass(frozen=True, kw_only=True)
class KeepInsideCut(DeferredStatement):
    """A cut whose cutter keeps what it encloses (``sense = 1``); ``name`` is the cut."""

    cutter: str


@dataclass(frozen=True, kw_only=True)
class NonGeometricNode(DeferredStatement):
    """``NON_GEOMETRIC_THERMAL_NODE``: a thermal node with no surface."""

    node_number: int | None


@dataclass(frozen=True, kw_only=True)
class SolidPrimitive(DeferredStatement):
    """A solid (``SOLID_*``), meshed in volume."""


class _Common(TypedDict):
    """The fields every record shares, as keyword arguments."""

    name: str
    function: str
    arguments: Mapping[str, Value]
    source: str
    line: int


def _text(arguments: Mapping[str, Value], key: str) -> str:
    value = arguments.get(key)
    return value if isinstance(value, str) else ""


@dataclass(frozen=True)
class _Kind:
    """How one kind is reported, until it is applied."""

    attribute: str
    singular: str
    plural: str
    consequence: str
    is_attribute: bool = False
    """An attribute of geometry that is built, rather than a construct of its own:
    reported as a warning, since nothing is missing from the model but the value."""


#: Every kind not applied yet, in the order they are reported.  The records of
#: ``non_geometric_nodes`` are kept as read; the builder applies them.
_KINDS = (
    _Kind(
        "conductive_interfaces",
        "conductive interface",
        "conductive interfaces",
        "no conductors are generated between the primitives they join",
    ),
    _Kind(
        "contact_zones",
        "contact zone",
        "contact zones",
        "no conductors are generated between the surfaces they name",
    ),
    _Kind("user_conductors", "user conductor", "user conductors", "they are not in the model"),
    _Kind(
        "boundary_conditions",
        "boundary condition",
        "boundary conditions",
        "no load or temperature is set from them",
    ),
    _Kind(
        "capacitance_overrides",
        "capacitance override",
        "capacitance overrides",
        "no capacitance is replaced by them",
    ),
    _Kind("groups", "GROUP", "GROUPs", "no group of references is kept"),
    _Kind(
        "face_attributes",
        "attribute definition on a face selection",
        "attribute definitions on a face selection",
        "the faces keep the attributes of their surface",
        is_attribute=True,
    ),
    _Kind(
        "through_thickness",
        "through-thickness setting",
        "through-thickness settings",
        "the shells keep the through-thickness setting they had",
        is_attribute=True,
    ),
    _Kind(
        "property_tables",
        "property table",
        "property tables",
        "nothing follows their dependence",
        is_attribute=True,
    ),
    _Kind(
        "side_labels",
        "side label",
        "side labels",
        "labels, sub-model names and criticalities are not on the nodes",
        is_attribute=True,
    ),
    _Kind(
        "keep_inside_cuts",
        "cut that keeps the inside",
        "cuts that keep the inside",
        "those cutters do not cut",
    ),
    _Kind("solid_primitives", "solid", "solids", "they are not in the model"),
)


@dataclass
class Deferred:
    """The records of one read, one list per kind, in file order."""

    conductive_interfaces: list[ConductiveInterface] = field(default_factory=list)
    contact_zones: list[ContactZone] = field(default_factory=list)
    user_conductors: list[UserConductor] = field(default_factory=list)
    boundary_conditions: list[BoundaryCondition] = field(default_factory=list)
    capacitance_overrides: list[CapacitanceOverride] = field(default_factory=list)
    groups: list[GeometryReferenceGroup] = field(default_factory=list)
    face_attributes: list[FaceAttributes] = field(default_factory=list)
    through_thickness: list[ThroughThickness] = field(default_factory=list)
    property_tables: list[PropertyTable] = field(default_factory=list)
    side_labels: list[SideLabel] = field(default_factory=list)
    keep_inside_cuts: list[KeepInsideCut] = field(default_factory=list)
    non_geometric_nodes: list[NonGeometricNode] = field(default_factory=list)
    solid_primitives: list[SolidPrimitive] = field(default_factory=list)

    def add_call(
        self,
        name: str,
        function: str,
        arguments: Mapping[str, Value],
        *,
        source: str,
        line: int,
    ) -> None:
        """Record an assigned call of :data:`DEFERRED_CALLS`."""
        common = _Common(
            name=name, function=function, arguments=arguments, source=source, line=line
        )
        upper = function.upper()
        if upper in CONTACT_ZONES:
            self.contact_zones.append(
                ContactZone(
                    **common,
                    source_reference=_text(arguments, "source_reference"),
                    destination_reference=_text(arguments, "destination_reference"),
                )
            )
        elif upper in USER_CONDUCTORS:
            self.user_conductors.append(
                UserConductor(
                    **common,
                    source_reference=_text(arguments, "source_reference"),
                    destination_reference=_text(arguments, "destination_reference"),
                )
            )
        elif upper in BOUNDARY_CONDITIONS:
            self.boundary_conditions.append(
                BoundaryCondition(**common, reference=_text(arguments, "reference"))
            )
        elif upper in PROPERTY_TABLES:
            self.property_tables.append(PropertyTable(**common))
        elif upper in CAPACITANCE_OVERRIDES:
            listed = arguments.get("element_list")
            items = listed if isinstance(listed, tuple) else (listed,)
            self.capacitance_overrides.append(
                CapacitanceOverride(
                    **common, elements=tuple(item for item in items if isinstance(item, str))
                )
            )

    def apply(self, diagnostics: DiagnosticCollector) -> None:
        """Apply every kind to the model; for now, report the ones that occur.

        A kind that becomes supported gets its own function here in place of
        :func:`_not_implemented`.
        """
        for kind in _KINDS:
            records: Sequence[DeferredStatement] = getattr(self, kind.attribute)
            if records:
                _not_implemented(records, kind, diagnostics)


def _not_implemented(
    records: Sequence[DeferredStatement], kind: _Kind, diagnostics: DiagnosticCollector
) -> None:
    """One diagnostic for a kind that is read but not applied, with its count."""
    count = len(records)
    noun = kind.singular if count == 1 else kind.plural
    names = sorted({record.name for record in records if record.name})
    shown = ", ".join(names[:5]) + (" ..." if len(names) > 5 else "")
    report = diagnostics.warning if kind.is_attribute else diagnostics.unsupported
    report(
        "ERG_NOT_IMPLEMENTED",
        f"{count} {noun} read but not applied: {kind.consequence}"
        + (f" ({shown})" if shown else ""),
    )
