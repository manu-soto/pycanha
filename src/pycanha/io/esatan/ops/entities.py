"""The names of a pycanha thermal model, as an operations block sees them.

:class:`ThermalModelView` implements :class:`~.model.ModelView` on a
:class:`~pycanha.ThermalModel` (or its mathematical model):

* node entities ``T12``, ``C12``, ``QI12``, ``QS``, ``QA``, ``QE``, ``QR``,
  ``A``, ``ALP``, ``EPS``, ``FX``-``FZ``, all DOUBLE PRECISION; ``T10(5)`` is
  the temperature of the fifth node after node 10 in ascending node numbers;
* conductors ``GL(1, 2)`` and ``GR(1, 2)``, in either node order, and
  ``GL(1, 2, 1)``; of a pair the deck defined more than once, each by its
  sequence number (``GL(1, 2, 2)``; ``GL(1, 2)`` is the first, as in
  ESATAN-TMS) when the view is given their values (``conductor_parts``);
* node identifiers ``D12``, ``B12``, ``X12``: the node's internal number
  (:mod:`.nodes`), an INTEGER, whichever of the three letters is written;
* user nodal entities declared to the view (``TMIN12``), whose values the
  view keeps;
* user constants (the model's parameters, typed by their value: an ``int`` is
  INTEGER, a ``float`` DOUBLE PRECISION, a ``str`` CHARACTER) and control
  constants (:data:`CONTROL_CONSTANTS`), which live in their own mapping;
* arrays, handed in as :class:`~.storage.FArray` objects.

Temperatures are shown to the block in the deck's units: ``temperature_offset``
is what the reader added to the deck's values (273.15 when it stored a
Celsius deck in kelvin, 0 when it kept the numbers as written), and is taken
off on reading and put back on writing.

Refused by name: the incident fluxes ``QAI``, ``QEI``, ``QSI`` (not held by
pycanha), the label ``L`` when the view has no labels, the conductor kinds
``GF``, ``GV``, ``GP``, ``M``, a pair of parallel conductors whose values
the view was not given (pycanha holds their sum), a sequence number above 1
on a pair the view holds one conductor for, and a parallel conductor given
by a data-block expression.
"""

from __future__ import annotations

import re
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc

from pycanha.tmm import keys as node_keys

from ..attributes import ESATAN_NODE_ATTRS
from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType, Value, convert, type_of
from .heater_states import HeaterStates
from .network import CouplingIndex, Joined
from .nodes import internal_number
from .storage import Constant, FArray, Ref

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Iterable,
        Mapping,
        MutableMapping,
        Sequence,
    )

__all__ = ["CONTROL_CONSTANTS", "CONTROL_DEFAULTS", "ThermalModelView"]

_R, _I, _C = FType.DOUBLE, FType.INTEGER, FType.CHARACTER
_REAL_CONTROLS = (
    *("ARITH", "CSGMIN", "DAMPM", "DAMPT", "DTCOUR", "DTIMEI", "DTIMEU", "DTMAX", "DTMIN"),
    *("DTPMAX", "DTROCA", "DTROCC", "ENBALA", "ENBALR", "ENBDM", "FCSGMN", "FRLXCA"),
    *("FRLXCC", "GRAVX", "GRAVY", "GRAVZ", "INBALA", "INBALR", "INBDM", "MINDP", "MINFLO"),
    *("OUTINT", "PABS", "PPOWER", "RELXCA", "RELXCC", "RELXMA", "RELXMB", "RELXMC"),
    *("RLCOUR", "STEFAN", "TABS", "TIMEM", "TIMEN", "TIMEND", "TIMEO"),
)
_INTEGER_CONTROLS = (
    *("FNCSGM", "FSTEPS", "LENGTH", "LOOPCT", "METHOD", "MLEVEL", "MODEL", "MSHORT"),
    *("NCSGMN", "NDTROC", "NFRLXC", "NLOOP", "NLOOPH", "NLOOPT", "NODES", "NODESM"),
    *("NRLXCC", "NRLXMC", "PRGFBK", "STEPCT", "SUMFLL", "SUMTHL", "TRACE", "WIDTH"),
)

#: ESATAN's control constants and their types.  Real ones are held in double
#: precision, as every value of ESATAN's database; a CHARACTER length of
#: ``None`` is not fixed.
CONTROL_CONSTANTS: dict[str, tuple[FType, int | None]] = {
    **dict.fromkeys(_REAL_CONTROLS, (_R, None)),
    **dict.fromkeys(_INTEGER_CONTROLS, (_I, None)),
    "FORMAT": (_C, 8),
    "HEADER": (_C, 132),
    "LINTYP": (_C, 6),
    "MODULE": (_C, 6),
    "OPBLOK": (_C, 10),
    "OUTIME": (_C, None),
    "PARNAM": (_C, 24),
    "QTRSOL": (_C, 3),
    "SOLTYP": (_C, 7),
    "SOLVER": (_C, None),
    "TFORM": (_C, 132),
    "TFORMF": (_C, 132),
    "THEAD": (_C, 132),
    "TIMELA": (_C, 3),
}

#: The default of each control constant that has one (user manual, table of
#: control constants).  The others are undefined until the model or a solver
#: sets them: ``NLOOP``, ``RELXCA``, ``DTIMEI``, ``OUTINT`` and what a solver
#: computes; so are ``NLOOPH`` and ``NLOOPT``, the loops of fluid solutions.
CONTROL_DEFAULTS: dict[str, Value] = {
    **dict.fromkeys(("ARITH", "DTMIN", "ENBALA", "ENBALR", "PABS"), 0.0),
    **dict.fromkeys(("GRAVX", "GRAVY", "GRAVZ", "TIMEM", "TIMEN", "TIMEND", "TIMEO"), 0.0),
    **dict.fromkeys(("DTMAX", "DTPMAX", "DTROCA", "INBALA"), 1.0e10),
    "DAMPM": 0.5,
    "DAMPT": 1.0,
    "INBALR": 1.0,
    "MINDP": 1.0e-3,
    "MINFLO": 1.0e-8,
    "RLCOUR": 0.5,
    "STEFAN": 5.6686e-8,
    "TABS": 273.15,
    **dict.fromkeys(("LOOPCT", "METHOD", "MSHORT", "STEPCT", "SUMFLL", "SUMTHL", "TRACE"), 0),
    "LENGTH": 1_000_000_000,
    "MLEVEL": 2,
    "PRGFBK": 10,
    "WIDTH": 80,
    **dict.fromkeys(("FORMAT", "TFORM", "TFORMF"), "*"),
    **dict.fromkeys(("HEADER", "MODULE", "OPBLOK", "SOLTYP", "SOLVER"), " "),
    "LINTYP": "SOLID",
    "OUTIME": "ALL",
    "PARNAM": "ORIGINAL",
    "QTRSOL": "YES",
    "TIMELA": "NO",
}

_NODE_ENTITY_RE = re.compile(r"(ALP|EPS|QAI|QEI|QSI|QA|QE|QI|QR|QS|FX|FY|FZ|T|C|A|L)([0-9]+)", re.I)
# An entity of a node of a submodel, as pycanha-core writes it: T:panel:3.
_SUBMODEL_ENTITY_RE = re.compile(
    r"(ALP|EPS|QAI|QEI|QSI|QA|QE|QI|QR|QS|FX|FY|FZ|T|C|A|L):([A-Za-z][A-Za-z0-9_]*):([0-9]+)", re.I
)
_NODE_ID_RE = re.compile(r"([DBX])([0-9]+)", re.I)
_USER_ENTITY_RE = re.compile(r"([A-Za-z](?:[A-Za-z0-9_]*[A-Za-z_])?)([0-9]+)")
#: Length of a CHARACTER user nodal entity (user manual, user-defined nodal entities).
USER_ENTITY_LENGTH = 24
_NOT_HELD = frozenset({"QAI", "QEI", "QSI"})
#: Names a view keeps read (:meth:`ThermalModelView._of_node`): more than the blocks of a
#: large deck name, and a bound for the reports, which ask for every entity of every node.
KEPT_NAMES = 50_000
#: The node attributes of the core by ESATAN's names, to read an entity of many nodes.
_ATTRIBUTES = {
    entity: getattr(pcc.tmm.NodeAttribute, attribute.upper())
    for entity, attribute in ESATAN_NODE_ATTRS.items()
}
_COUPLINGS = {"GL": "conductive_couplings", "GR": "radiative_couplings"}
_VERSIONS = {"GL": "conductive", "GR": "radiative"}  # of tmm.structure_versions()
_OTHER_CONDUCTORS = frozenset({"GF", "GV", "GP", "M"})


#: A place of the model a view can follow: ``("QI", node key)``, ``("GL", key, key)`` with the
#: lower key first, or ``("", "QLOAD")`` for a constant.
Place = tuple[str | int, ...]


class NodeEntity(Ref):
    """One attribute of one node, the node by its key (its number for a node of ROOT)."""

    ftype = FType.DOUBLE

    def __init__(
        self,
        nodes: Any,
        number: int,
        entity: str,
        offset: float = 0.0,
        written: dict[int, tuple[float, float]] | None = None,
        text: str | None = None,
        note: Callable[[], None] | None = None,
    ) -> None:
        attribute = ESATAN_NODE_ATTRS[entity]
        getter = getattr(nodes, f"get_{attribute}")
        setter = getattr(nodes, f"set_{attribute}")
        node_number, submodel = node_keys.split(number)
        if submodel == node_keys.ROOT:
            self._get = lambda: getter(node_number)
            self._set = lambda value: setter(node_number, value)
        else:
            self._get = lambda: getter(node_number, submodel=submodel)
            self._set = lambda value: setter(node_number, value, submodel=submodel)
        self.nodes = nodes
        self.number = number
        self.entity = entity
        self.offset = offset
        self.written = written
        self.text = text if text is not None else f"{entity}{number}"
        self.note = note

    @property
    def place(self) -> Place:
        return (self.entity, self.number)

    def describe(self) -> str:
        return self.text

    def get(self) -> Value:
        written = None if self.written is None else self.written.get(self.number)
        return _in_deck(float(self._get()), self.offset, written)

    def _store(self, value: Value) -> None:
        self._set(float(value) + self.offset)
        if self.written is not None:
            self.written[self.number] = (float(value), float(self._get()))
        if self.note is not None:
            self.note()


def _in_deck(stored: float, offset: float, written: tuple[float, float] | None) -> float:
    """What a block reads of a value the model holds as ``stored``.

    ``written`` is a value of the deck and what it became in the model.  While
    the model still holds that, the deck's own value is read: 25.3 + 273.15 -
    273.15 is not 25.3 in floating point.
    """
    if written is not None and written[1] == stored:
        return written[0]
    return stored - offset


def _is_identifier(found: Ref) -> bool:
    """Whether ``found`` is an internal node number (``D12``), and not a label."""
    return isinstance(found, Constant) and found.ftype is FType.INTEGER


class UserNodeEntity(Ref):
    """One user-defined nodal entity of one node, kept by the view."""

    def __init__(self, entity: str, ftype: FType, number: int, values: dict[int, Value]) -> None:
        self.entity = entity
        self.ftype = ftype
        self.length = USER_ENTITY_LENGTH if ftype is FType.CHARACTER else None
        self.number = number
        self.values = values

    def describe(self) -> str:
        return f"{self.entity}{self.number}"

    def get(self) -> Value:
        if self.number in self.values:
            return self.values[self.number]
        return convert("" if self.ftype is FType.CHARACTER else 0, self.ftype, self.length)

    def _store(self, value: Value) -> None:
        self.values[self.number] = value


class Conductor(Ref):
    """A conductor between two nodes."""

    ftype = FType.DOUBLE

    def __init__(
        self,
        couplings: Any,
        kind: str,
        first: int,
        second: int,
        text: str | None = None,
        note: Callable[[], None] | None = None,
    ) -> None:
        self.note = note
        self.couplings = couplings
        self.kind = kind
        self.first = first
        self.second = second
        n1, s1 = node_keys.split(first)
        n2, s2 = node_keys.split(second)
        self._pair = (n1, n2)
        self._submodels: dict[str, int] = (
            {} if s1 == s2 == node_keys.ROOT else {"submodel_1": s1, "submodel_2": s2}
        )
        self.text = text if text is not None else f"{kind}({first}, {second})"

    @property
    def place(self) -> Place:
        return (self.kind, *sorted((self.first, self.second)))

    def describe(self) -> str:
        return self.text

    def get(self) -> Value:
        return float(self.couplings.get_coupling_value(*self._pair, **self._submodels))

    def _store(self, value: Value) -> None:
        self.couplings.set_coupling_value(*self._pair, float(value), **self._submodels)
        if self.note is not None:
            self.note()


class ConductorPart(Conductor):
    """One of the parallel conductors of a pair, by its sequence number.

    pycanha's coupling holds the pair's sum. ``parts``, shared by every
    reference to the pair, holds the value of each conductor in the deck's
    order (``None`` for one given by a data-block expression); a store sets
    its own and writes their sum, added in that order, to the coupling.
    ``read`` has the numbers of those a data-block expression reads: the
    formula holds the values of the others, which may not change.
    """

    def __init__(
        self,
        couplings: Any,
        kind: str,
        first: int,
        second: int,
        parts: list[float | None],
        sequence: int,
        text: str | None = None,
        read: Collection[int] = (),
        note: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(couplings, kind, first, second, text, note)
        self.parts = parts
        self.sequence = sequence
        self.read = read

    def describe(self) -> str:
        return f"{self.text[:-1]}, {self.sequence})"

    def get(self) -> Value:
        return self._literal_parts()[self.sequence - 1]

    def _store(self, value: Value) -> None:
        parts = self._literal_parts()
        if parts[self.sequence - 1] != float(value) and set(self.read) - {self.sequence}:
            raise OpsUnsupportedError(
                "parallel conductor beside one an expression reads",
                f"{self.describe()} is given another value, and a data-block expression reads "
                "another conductor of the pair; its formula holds the value this one had",
            )
        parts[self.sequence - 1] = float(value)
        self.parts[self.sequence - 1] = float(value)
        Conductor._store(self, _in_order(parts))

    def _literal_parts(self) -> list[float]:
        """The values of the pair's conductors, once the coupling is known to hold their sum."""
        parts = [part for part in self.parts if part is not None]
        if len(parts) != len(self.parts):
            raise OpsUnsupportedError(
                "parallel conductor given by an expression",
                f"{self.describe()}: a conductor of the pair is given by a data-block "
                "expression; pycanha holds only the pair's sum",
            )
        total = _in_order(parts)
        held = float(Conductor.get(self))
        if abs(held - total) > 1e-12 * max(abs(held), abs(total)):
            raise OpsUnsupportedError(
                "parallel conductors changed as a whole",
                f"{self.text} holds {held!r}, not the sum "
                f"{total!r} of its conductors: it was changed other than by sequence number",
            )
        return parts


def _in_order(values: Sequence[float]) -> float:
    """The values added one by one, first to last, as the reader adds a pair's conductors."""
    total = 0.0
    for value in values:
        total += value
    return total


class _Stored(Ref):
    """A constant kept in a mapping-like store under ``name``."""

    def __init__(
        self,
        name: str,
        ftype: FType,
        length: int | None,
        read: Any,
        write: Any,
    ) -> None:
        self.name = name
        self.ftype = ftype
        self.length = length
        self._read = read
        self._write = write
        self.note: Callable[[], None] | None = None

    def describe(self) -> str:
        return f"constant {self.name}"

    def get(self) -> Value:
        value: Value | None = self._read(self.name)
        if value is None:
            msg = f"control constant {self.name} has no value here"
            raise OpsRuntimeError(msg, code="OPS_UNDEFINED")
        return convert(value, self.ftype, self.length)

    def _store(self, value: Value) -> None:
        self._write(self.name, value)
        if self.note is not None:
            self.note()


class ThermalModelView:
    """A pycanha model's nodes, conductors, constants and arrays, by ESATAN name.

    ``conductor_parts`` gives the conductors of each pair the deck defined
    more than once, by ``(kind, node, node)``: their values in the deck's
    order, ``None`` for one given by a data-block expression (the reader's
    :attr:`~pycanha.io.ESATANReader.conductor_parts`).  pycanha's coupling
    keeps their sum; a block reads and writes each by its sequence number,
    as in ESATAN-TMS.  ``parallel`` lists such pairs whose values the view is
    not given: a block reading or writing one of them is refused.
    ``conductors_read`` gives the numbers of those conductors that a data-block
    expression reads (:attr:`~pycanha.io.ESATANReader.conductors_read`): a
    block that changes another of the pair is refused.
    ``labels`` gives the node labels of the deck, which node
    groups may select by and ``L12`` reads; pycanha's nodes do not hold them.

    ``deck_temperatures`` gives the temperatures as the deck wrote them: while
    the model still holds what such a value became, ``T12`` reads the deck's
    number exactly (``T1 = 25.3D0`` then ``T1 .EQ. 25.3D0`` is true, as in
    ESATAN), and so does a temperature a block assigns.  ``types`` gives the
    declared type of a user constant (an untyped one takes the type of its
    value), which may differ from what the model's parameter holds: a REAL
    store of an untyped ``STATE = 0`` is read and written as INTEGER.
    ``name`` is the model's name (``SUBMOD``); by default the pycanha model's.

    ``user_node_entities`` declares ESATAN's user-defined nodal entities (the
    ``$USER_NODE_ENTITIES`` of the global file) by name and type (REAL is
    held as DOUBLE PRECISION; CHARACTER has 24 characters).  The view keeps
    their values: ``TMIN12`` is entity ``TMIN`` of node 12.  A REAL or INTEGER
    value starts at zero, as in ESATAN-TMS; a CHARACTER one starts blank (not
    measured).

    ``inactive`` names the inactive nodes of the deck (type ``X``), which the
    model does not hold: a block using one is refused by name.
    """

    def __init__(
        self,
        model: Any,
        *,
        arrays: Mapping[str, FArray] | None = None,
        control: MutableMapping[str, Value] | None = None,
        temperature_offset: float = 0.0,
        parallel: Iterable[tuple[str, int | str, int | str]] = (),
        labels: Mapping[int, str] | Mapping[int | str, str] | None = None,
        deck_temperatures: Mapping[int, float] | Mapping[int | str, float] | None = None,
        types: Mapping[str, FType] | None = None,
        name: str | None = None,
        user_node_entities: Mapping[str, FType] | None = None,
        conductor_parts: Mapping[tuple[str, int, int], Sequence[float | None]]
        | Mapping[tuple[str, int | str, int | str], Sequence[float | None]]
        | None = None,
        inactive: Iterable[int | str] = (),
        conductors_read: Mapping[tuple[str, int | str, int | str], Collection[int]] | None = None,
    ) -> None:
        self.tmm = model.tmm if hasattr(model, "tmm") else model
        self.name = name if name is not None else str(getattr(self.tmm, "name", ""))
        self._user_entities: dict[str, tuple[str, FType]] = {}
        self._user_values: dict[str, dict[int, Value]] = {}
        for declared, ftype in (user_node_entities or {}).items():
            if ftype not in (FType.DOUBLE, FType.INTEGER, FType.CHARACTER):
                msg = f"user nodal entity {declared} must be REAL, INTEGER or CHARACTER"
                raise ValueError(msg)
            self._user_entities[declared.upper()] = (declared, ftype)
            self._user_values[declared.upper()] = {}
        self.arrays = dict(arrays or {})
        self._array_names = {name.upper(): name for name in self.arrays}
        self.control: MutableMapping[str, Value] = control if control is not None else {}
        self.temperature_offset = temperature_offset
        self.parallel = {
            (kind.upper(), *sorted((self._key_of(a), self._key_of(b)))) for kind, a, b in parallel
        }
        # The conductors of each parallel pair, by node key like everything else.
        self.conductor_parts: dict[tuple[str, int, int], list[float | None]] = {}
        for (kind, a, b), values in (conductor_parts or {}).items():
            key_a, key_b = self._key_of(a), self._key_of(b)
            self.conductor_parts[(kind.upper(), min(key_a, key_b), max(key_a, key_b))] = [
                None if v is None else float(v) for v in values
            ]
        self._conductors_read: dict[tuple[str, int, int], frozenset[int]] = {}
        for (kind, a, b), numbers in (conductors_read or {}).items():
            low, high = sorted((self._key_of(a), self._key_of(b)))
            self._conductors_read[(kind.upper(), low, high)] = frozenset(numbers)
        # Labels and deck temperatures by node: a number (ROOT) or a node of a
        # submodel as pycanha-core writes it ("panel:3"), as the reader keys them.
        self.labels = (
            {self._key_of(node): text for node, text in labels.items()}
            if labels is not None
            else None
        )
        self.types = {name.upper(): ftype for name, ftype in (types or {}).items()}
        self._inactive = frozenset(self._key_of(node) for node in inactive)
        self._places: list[int] = []
        self.by_expression: frozenset[Place] = frozenset()
        self._followed: Collection[Place] = ()
        self._on_assigned: Callable[[Place], None] | None = None
        #: The heaters defined with arrays, by name (:mod:`.heaters`).
        self.heater_arrays: dict[str, Any] = {}
        self.heater_tables: dict[str, Any] = {}
        self.heater_states = HeaterStates(self.tmm)
        self._deck_temperatures: dict[int, tuple[float, float]] = {}
        for node, deck in (deck_temperatures or {}).items():
            key = self._key_of(node)
            if node_keys.is_node(self.tmm, key):
                held = node_keys.get(self.tmm, "T", key)
                self._deck_temperatures[key] = (float(deck), held)
        self._numbers: list[int] = []
        self._pairs: dict[str, set[tuple[int, int]]] = {}
        self._indices: dict[str, tuple[int, CouplingIndex]] = {}
        self._constant_names: dict[str, str] = {}
        self._names: dict[str, Ref | None] = {}
        self._names_of: tuple[int | float, ...] | None = None
        self._given_names = 0  # How often follow() or refresh() changed what names are.
        self.refresh()

    def follow(
        self,
        places: Collection[Place],
        assigned: Callable[[Place], None],
        *,
        expressions: Collection[Place] = (),
    ) -> None:
        """Have ``assigned`` called with each of ``places`` a block gives a value, once it has.

        ``("STATUS", key)`` is the status of a node.
        ``expressions`` are the places the data blocks give by an expression.
        """
        self._followed, self._on_assigned = places, assigned
        self.by_expression = frozenset(expressions)
        self._given_names += 1

    def _note(self, *place: str | int) -> Callable[[], None] | None:
        if self._on_assigned is None or place not in self._followed:
            return None
        return partial(self._on_assigned, place)

    def key_of(self, node: int | str) -> int:
        """The key of a node, given as the reader gives it: ``3`` or ``"panel:3"``."""
        return self._key_of(node)

    def _key_of(self, node: int | str) -> int:
        """The key of a node given by number or as ``"panel:3"`` (see :mod:`pycanha.tmm.keys`)."""
        if isinstance(node, int):
            return node
        key = node_keys.parse(self.tmm, node)
        if key is None:
            raise OpsRuntimeError(f"node {node}: no such submodel", code="OPS_UNKNOWN_NODE")
        return key

    def _text(self, key: int) -> str:
        """A node as pycanha-core writes it (``"12"``, ``"panel:12"``)."""
        return node_keys.label(self.tmm, key)

    def refresh(self) -> None:
        """Read the model's nodes, conductor pairs and constant names again.

        Nodes are held by key: a node of ROOT by its number, so a model without
        submodels sees its node numbers; a node of a submodel by its 64-bit key
        (:mod:`pycanha.tmm.keys`), after every node of ROOT.
        """
        self._numbers = sorted(node_keys.keys(self.tmm))
        self._places = sorted({*self._numbers, *self._inactive})
        self._pairs = {}
        for kind, attribute in _COUPLINGS.items():
            first, second, _ = node_keys.coupling_keys(getattr(self.tmm, attribute))
            self._pairs[kind] = {
                (min(int(a), int(b)), max(int(a), int(b)))
                for a, b in zip(first, second, strict=True)
            }
        self._given_names += 1
        parameters = self.tmm.parameters
        names = [n for n in parameters.data if not parameters.is_internal_parameter(n)]
        self._constant_names = {n: n for n in names}
        for name in names:
            self._constant_names.setdefault(name.upper(), name)

    # -- NodeTable -----------------------------------------------------------

    def node_numbers(self) -> list[int]:
        """Every node of the model by key, ascending: the node numbers when it has no submodels."""
        return list(self._numbers)

    def node_places(self) -> list[int]:
        """Every node by key in the order of ESATAN's internal numbers, the inactive ones too."""
        return list(self._places)

    def node_name(self, number: int) -> str:
        """A node by key as pycanha-core writes it: ``"12"``, ``"panel:12"``."""
        return self._text(number)

    def submodel_names(self) -> dict[int, str]:
        """The name of each submodel that holds nodes, by its id in a node's key."""
        ids = {node_keys.submodel(key) for key in self._numbers} - {node_keys.ROOT}
        return {submodel: self.tmm.submodel_name(submodel) for submodel in sorted(ids)}

    def node_label(self, number: int) -> str | None:
        """The deck's label of a node (``""`` if it has none); ``None`` without labels."""
        if self.labels is None:
            return None
        return self.labels.get(number, "")

    def node_values(self, entity: str, numbers: Sequence[int]) -> list[float] | None:
        """The values of a nodal entity (``"T"``) at the nodes ``numbers``, read together.

        ``None`` for an entity that is read name by name, if a node does not
        exist, which its name says, and in a view with its own :meth:`lookup`.
        """
        attribute = _ATTRIBUTES.get(entity)
        if attribute is None or type(self).lookup is not ThermalModelView.lookup:
            return None
        held = node_keys.get_values(self.tmm, attribute, numbers)
        if np.isnan(held).any():
            return None
        values: list[float] = held.tolist()
        if entity != "T":
            return values
        written, offset = self._deck_temperatures, self.temperature_offset
        return [
            _in_deck(stored, offset, written.get(number))
            for number, stored in zip(numbers, values, strict=True)
        ]

    # -- NodeStatus ----------------------------------------------------------

    def node_status(self, number: int) -> str:
        """``"D"`` for a diffusive node, ``"B"`` for a boundary node."""
        self._node_entity("T", number)  # an unknown node is an error
        node_number, submodel = node_keys.split(number)
        nodes = self.tmm.nodes
        node_type = (
            nodes.get_type(node_number)
            if submodel == node_keys.ROOT
            else nodes.get_type(node_number, submodel=submodel)
        )
        return "B" if node_type == pcc.tmm.NodeType.BOUNDARY else "D"

    def set_node_status(self, number: int, status: str) -> None:
        """Make a node diffusive (``"D"``) or a boundary (``"B"``), keeping its values.

        This changes the network's structure; a solver set up before must be
        set up again (the model's ``structure_version`` tells).
        """
        self._node_entity("T", number)
        kinds = {"D": pcc.tmm.NodeType.DIFFUSIVE, "B": pcc.tmm.NodeType.BOUNDARY}
        node_number, submodel = node_keys.split(number)
        if submodel == node_keys.ROOT:
            self.tmm.nodes.set_type(node_number, kinds[status])
        else:
            self.tmm.nodes.set_type(node_number, kinds[status], submodel=submodel)
        changed = self._note("STATUS", number)
        if changed is not None:
            changed()

    # -- Network -------------------------------------------------------------

    def couplings(self, kind: str) -> list[tuple[int, int, float]]:
        """Every ``GL`` or ``GR`` conductor of the model as (node, node, value), nodes by key."""
        attribute = _COUPLINGS.get(kind.upper())
        if attribute is None:
            raise OpsUnsupportedError(f"{kind} conductor", f"{kind} conductors are not held")
        first, second, values = node_keys.coupling_keys(getattr(self.tmm, attribute))
        return [(int(a), int(b), float(g)) for a, b, g in zip(first, second, values, strict=True)]

    def conductors_between(
        self, kind: str, first: Collection[int], second: Collection[int]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(i, j, value)``: the ``GL`` or ``GR`` conductors between a node ``i``
        of ``first`` and a node ``j`` of ``second``, nodes by key, with their
        present values; one with both nodes in both sets comes twice.

        The conductors are sorted by node once for each structure of the
        network (:class:`~.network.CouplingIndex`), so a request does not read
        them all.
        """
        joined, values = self.joined_nodes(kind, first, second)
        return joined.first, joined.second, values

    def joined_nodes(
        self, kind: str, first: Collection[int], second: Collection[int]
    ) -> tuple[Joined, np.ndarray]:
        """:meth:`conductors_between`, with the nodes as the index keeps them.

        The routines ask this one: a view that shows other conductors overrides it.
        """
        attribute = _COUPLINGS.get(kind.upper())
        if attribute is None:
            raise OpsUnsupportedError(f"{kind} conductor", f"{kind} conductors are not held")
        couplings = getattr(self.tmm, attribute)
        version = getattr(self.tmm.structure_versions(), _VERSIONS[kind.upper()])
        held = self._indices.get(kind.upper())
        if held is None or held[0] != version:
            held = version, CouplingIndex(*node_keys.coupling_keys(couplings)[:2])
            self._indices[kind.upper()] = held
        joined = held[1].joined(first, second)
        i, j = joined.first, joined.second
        if len(i) and node_keys.submodel(int(max(i.max(), j.max()))) != node_keys.ROOT:
            # The bulk read takes node numbers; the nodes of ROOT have the lowest keys.
            pairs = zip(i.tolist(), j.tolist(), strict=True)
            values = [Conductor(couplings, kind, a, b).get() for a, b in pairs]
            return joined, np.array(values)
        return joined, couplings.get_values(i, j)

    # -- ModelView -----------------------------------------------------------

    def lookup(self, name: str) -> Ref | FArray | None:
        """A node entity, a constant or an array called ``name``."""
        of_node = self._of_node(name)
        if of_node is not None:
            return of_node
        key = name.upper()
        if key in CONTROL_CONSTANTS:
            return self._control(key)
        constant = self._constant_names.get(name) or self._constant_names.get(key)
        if constant is not None:
            found = self._parameter(constant)
            found.note = self._note("", key)
            return found
        return self.arrays.get(self.array_name(name))

    def lookup_applied(self, name: str, args: Sequence[Value]) -> Ref | None:
        """``GL(1, 2)``, ``GR(1, 2, 1)``, ``T10(5)``; ``None`` for other names."""
        key = name.upper()
        if key in _COUPLINGS:
            return self._conductor(key, args)
        if key in _OTHER_CONDUCTORS:
            raise OpsUnsupportedError(
                f"{key} conductor", f"{key} conductors are not held by pycanha"
            )
        match = _NODE_ENTITY_RE.fullmatch(name)
        if match is None:
            return None
        if len(args) != 1 or type_of(args[0]) is not FType.INTEGER:
            msg = f"{name}(...) takes one INTEGER node offset"
            raise OpsRuntimeError(msg, code="OPS_TYPE")
        base = int(match.group(2))
        return self._offset_node(match.group(1).upper(), name, base, args)

    def _offset_node(self, entity: str, name: str, base: int, args: Sequence[Value]) -> Ref:
        """``T10(5)``: the entity of the node ``args[0]`` places after node ``base``.

        Among all the nodes, as ESATAN counts them: the inactive ones too, and
        those of the submodels after the main model's.
        """
        position = internal_number(self._places, base) - 1
        if position < 0:
            raise OpsRuntimeError(f"node {base} does not exist", code="OPS_UNKNOWN_NODE")
        target = position + int(args[0])
        if not 0 <= target < len(self._places):
            msg = f"{name}({args[0]}) is past the model's node numbers"
            raise OpsRuntimeError(msg, code="OPS_UNKNOWN_NODE")
        return self._node_entity(entity, self._places[target])

    # -- helpers -------------------------------------------------------------

    def _node_entity(self, entity: str, number: int) -> NodeEntity:
        if entity in _NOT_HELD:
            text = self._entity_text(entity, number)
            raise OpsUnsupportedError(
                f"node entity {entity}", f"{text}: pycanha holds no {entity} of a node"
            )
        if number in self._inactive:
            raise OpsUnsupportedError(
                "entity of an inactive node",
                f"{self._entity_text(entity, number)}: the node is inactive in the deck, and "
                "pycanha's model does not hold it",
            )
        if not node_keys.is_node(self.tmm, number):
            raise OpsRuntimeError(
                f"node {self._text(number)} does not exist", code="OPS_UNKNOWN_NODE"
            )
        text = self._entity_text(entity, number)
        if entity != "T":
            note = self._note(entity, number)
            return NodeEntity(self.tmm.nodes, number, entity, text=text, note=note)
        return NodeEntity(
            self.tmm.nodes,
            number,
            "T",
            self.temperature_offset,
            self._deck_temperatures,
            text=text,
            note=self._note("T", number),
        )

    def _entity_text(self, entity: str, key: int) -> str:
        """``T12`` for a node of ROOT, ``T:panel:12`` for one of a submodel."""
        if node_keys.submodel(key) == node_keys.ROOT:
            return f"{entity}{key}"
        return f"{entity}:{self._text(key)}"

    def names_version(self) -> tuple[int | float, ...]:
        """The same while every name that is of no array is what it was."""
        nodes = self.tmm.structure_versions().nodes
        return nodes, self.temperature_offset, self._given_names

    def array_name(self, name: str) -> str:
        """The key in :attr:`arrays` of what a block calls ``name`` (any case)."""
        return name if name in self.arrays else self._array_names.get(name.upper(), "")

    def _of_node(self, name: str) -> Ref | None:
        """A name made of an entity and a node number (``T12``, ``L12``, a user
        entity, the identifier ``D12``); ``None`` for any other name.

        A statement asks for the same names at every iteration of a solver, so
        the entities of nodes, and the names that are not of a node, are kept
        while the model has the same nodes.
        """
        names_of = self.names_version()
        if names_of != self._names_of or len(self._names) >= KEPT_NAMES:
            self._names, self._names_of = {}, names_of
        if name in self._names:
            return self._names[name]
        found = self._read_of_node(name)
        if found is None or isinstance(found, NodeEntity) or _is_identifier(found):
            self._names[name] = found
        return found

    def _read_of_node(self, name: str) -> Ref | None:
        """:meth:`_of_node` from the name's text."""
        match = _NODE_ENTITY_RE.fullmatch(name)
        if match is not None:
            entity, key = match.group(1).upper(), int(match.group(2))
            return self._label(key) if entity == "L" else self._node_entity(entity, key)
        in_submodel = _SUBMODEL_ENTITY_RE.fullmatch(name)
        if in_submodel is not None:
            # T:panel:12, a node of a submodel (by key).
            entity = in_submodel.group(1).upper()
            key = self._key_of(f"{in_submodel.group(2)}:{in_submodel.group(3)}")
            return self._label(key) if entity == "L" else self._node_entity(entity, key)
        identifier = _NODE_ID_RE.fullmatch(name)
        # A user entity the view declares as B or X keeps its name: X12 is its value at node 12.
        if identifier is not None and identifier.group(1).upper() not in self._user_entities:
            return self._node_id(name, int(identifier.group(2)))
        user = _USER_ENTITY_RE.fullmatch(name)
        if user is not None and user.group(1).upper() in self._user_entities:
            return self._user_entity(user.group(1).upper(), int(user.group(2)))
        return None

    def _user_entity(self, key: str, number: int) -> UserNodeEntity:
        if not node_keys.is_node(self.tmm, number):
            raise OpsRuntimeError(f"node {number} does not exist", code="OPS_UNKNOWN_NODE")
        declared, ftype = self._user_entities[key]
        return UserNodeEntity(declared, ftype, number, self._user_values[key])

    def user_constants(self) -> list[str]:
        """The names of the model's user constants (its parameters), sorted."""
        return sorted(set(self._constant_names.values()))

    def user_entity(self, name: str) -> str | None:
        """The declared name of user nodal entity ``name`` (any case); ``None``
        when the view has no such entity."""
        found = self._user_entities.get(name.strip().upper())
        return found[0] if found is not None else None

    def _node_id(self, name: str, number: int) -> Constant:
        internal = internal_number(self._places, number)
        if internal == 0:
            msg = f"{name}: node {number} does not exist"
            raise OpsRuntimeError(msg, code="OPS_UNKNOWN_NODE")
        return Constant(internal, FType.INTEGER)

    def _label(self, number: int) -> Constant:
        if self.labels is None:
            raise OpsUnsupportedError(
                "node entity L", f"L{number}: the model view holds no node labels"
            )
        if not node_keys.is_node(self.tmm, number):
            raise OpsRuntimeError(
                f"node {self._text(number)} does not exist", code="OPS_UNKNOWN_NODE"
            )
        return Constant(self.labels.get(number, ""), FType.CHARACTER)

    def _conductor(self, kind: str, args: Sequence[Value]) -> Conductor:
        if (
            len(args) not in (2, 3)
            or any(type_of(a) not in (FType.INTEGER, FType.CHARACTER) for a in args[:2])
            or (len(args) == 3 and type_of(args[2]) is not FType.INTEGER)
        ):
            msg = f"{kind}(n1, n2[, sequence]) takes INTEGER node numbers"
            raise OpsRuntimeError(msg, code="OPS_TYPE")
        # A node of a submodel comes as its text, "panel:3" (the parser's form
        # of GL(panel:3, 5)).
        first, second = (
            self._key_of(str(a)) if type_of(a) is FType.CHARACTER else int(a) for a in args[:2]
        )
        sequence = int(args[2]) if len(args) == 3 else 1
        pair = (min(first, second), max(first, second))
        text = f"{kind}({self._text(first)}, {self._text(second)})"
        if not self._inactive.isdisjoint(pair):
            raise OpsUnsupportedError(
                "conductor of an inactive node",
                f"{text}: a node of it is inactive in the deck, and pycanha's model leaves out "
                "such nodes and their conductors",
            )
        parts = self.conductor_parts.get((kind, *pair))
        if parts is not None and pair in self._pairs[kind]:
            if not 1 <= sequence <= len(parts):
                msg = f"{text[:-1]}, {sequence}): the pair has {len(parts)} conductors"
                raise OpsRuntimeError(msg, code="OPS_UNKNOWN_CONDUCTOR")
            couplings = getattr(self.tmm, _COUPLINGS[kind])
            read = self._conductors_read.get((kind, *pair), frozenset())
            note = self._note(kind, *pair)
            return ConductorPart(couplings, kind, first, second, parts, sequence, text, read, note)
        if sequence < 1:
            msg = f"{text[:-1]}, {sequence}): a sequence number starts at 1"
            raise OpsRuntimeError(msg, code="OPS_UNKNOWN_CONDUCTOR")
        if sequence != 1:
            raise OpsUnsupportedError(
                "conductor sequence number above 1",
                f"{text[:-1]}, {sequence}): the view holds one conductor for the pair",
            )
        if (kind, *pair) in self.parallel:
            raise OpsUnsupportedError(
                "parallel conductors",
                f"{text} is defined more than once; pycanha holds their sum",
            )
        if pair not in self._pairs[kind]:
            raise OpsRuntimeError(f"{text} does not exist", code="OPS_UNKNOWN_CONDUCTOR")
        couplings, note = getattr(self.tmm, _COUPLINGS[kind]), self._note(kind, *pair)
        return Conductor(couplings, kind, first, second, text, note)

    def _parameter(self, name: str) -> _Stored:
        parameters = self.tmm.parameters
        value = parameters.get_parameter(name)
        declared = self.types.get(name.upper())
        if declared is not None and not isinstance(value, str | bool):
            # Write back in the parameter's own Python type, or pycanha keeps
            # the old value.
            kind = type(value)

            def write(key: str, new: Value) -> None:
                if kind is int and new % 1:
                    raise OpsRuntimeError(
                        f"{name} = {float(new):g}: the model holds the {declared.name} constant "
                        f"{name} as a whole number, which would lose the decimals; give the "
                        "model a float",
                        code="OPS_TYPE",
                    )
                parameters.set_parameter(key, kind(new))

            return _Stored(name, declared, None, parameters.get_parameter, write)
        if isinstance(value, bool):
            ftype = FType.LOGICAL
        elif isinstance(value, int):
            ftype = FType.INTEGER
        elif isinstance(value, float):
            ftype = FType.DOUBLE
        elif isinstance(value, str):
            ftype = FType.CHARACTER
        else:
            raise OpsUnsupportedError(
                "constant that is not a scalar", f"constant {name} holds a {type(value).__name__}"
            )
        length = len(value) if isinstance(value, str) else None
        return _Stored(name, ftype, length, parameters.get_parameter, parameters.set_parameter)

    def _control(self, name: str) -> _Stored:
        ftype, length = CONTROL_CONSTANTS[name]

        def read(key: str) -> Value | None:
            return self.control.get(key, CONTROL_DEFAULTS.get(key))

        return _Stored(name, ftype, length, read, self.control.__setitem__)
