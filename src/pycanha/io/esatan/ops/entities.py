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

import bisect
import math
import re
from typing import TYPE_CHECKING, Any

import pycanha_core as pcc

from ..attributes import ESATAN_NODE_ATTRS
from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType, Value, convert, type_of
from .nodes import internal_number
from .storage import Constant, FArray, Ref

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, MutableMapping, Sequence

__all__ = ["CONTROL_CONSTANTS", "ThermalModelView"]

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

_NODE_ENTITY_RE = re.compile(r"(ALP|EPS|QAI|QEI|QSI|QA|QE|QI|QR|QS|FX|FY|FZ|T|C|A|L)([0-9]+)", re.I)
_NODE_ID_RE = re.compile(r"([DBX])([0-9]+)", re.I)
_USER_ENTITY_RE = re.compile(r"([A-Za-z](?:[A-Za-z0-9_]*[A-Za-z_])?)([0-9]+)")
#: Length of a CHARACTER user nodal entity (user manual, user-defined nodal entities).
USER_ENTITY_LENGTH = 24
_NOT_HELD = frozenset({"QAI", "QEI", "QSI"})
_COUPLINGS = {"GL": "conductive_couplings", "GR": "radiative_couplings"}
_OTHER_CONDUCTORS = frozenset({"GF", "GV", "GP", "M"})


class NodeEntity(Ref):
    """One attribute of one node."""

    ftype = FType.DOUBLE

    def __init__(
        self,
        nodes: Any,
        number: int,
        entity: str,
        offset: float = 0.0,
        written: dict[int, tuple[float, float]] | None = None,
    ) -> None:
        attribute = ESATAN_NODE_ATTRS[entity]
        self._get = getattr(nodes, f"get_{attribute}")
        self._set = getattr(nodes, f"set_{attribute}")
        self.number = number
        self.entity = entity
        self.offset = offset
        self.written = written

    def describe(self) -> str:
        return f"{self.entity}{self.number}"

    def get(self) -> Value:
        stored = float(self._get(self.number))
        if self.written is not None:
            # The deck's own value while the model still holds what it became:
            # 25.3 + 273.15 - 273.15 is not 25.3 in floating point.
            deck, held = self.written.get(self.number, (0.0, math.nan))
            if held == stored:
                return deck
        return stored - self.offset

    def _store(self, value: Value) -> None:
        self._set(self.number, float(value) + self.offset)
        if self.written is not None:
            self.written[self.number] = (float(value), float(self._get(self.number)))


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

    def __init__(self, couplings: Any, kind: str, first: int, second: int) -> None:
        self.couplings = couplings
        self.kind = kind
        self.first = first
        self.second = second

    def describe(self) -> str:
        return f"{self.kind}({self.first}, {self.second})"

    def get(self) -> Value:
        return float(self.couplings.get_coupling_value(self.first, self.second))

    def _store(self, value: Value) -> None:
        self.couplings.set_coupling_value(self.first, self.second, float(value))


class ConductorPart(Conductor):
    """One of the parallel conductors of a pair, by its sequence number.

    pycanha's coupling holds the pair's sum. ``parts``, shared by every
    reference to the pair, holds the value of each conductor in the deck's
    order (``None`` for one given by a data-block expression); a store sets
    its own and writes their sum, added in that order, to the coupling.
    """

    def __init__(
        self,
        couplings: Any,
        kind: str,
        first: int,
        second: int,
        parts: list[float | None],
        sequence: int,
    ) -> None:
        super().__init__(couplings, kind, first, second)
        self.parts = parts
        self.sequence = sequence

    def describe(self) -> str:
        return f"{self.kind}({self.first}, {self.second}, {self.sequence})"

    def get(self) -> Value:
        return self._literal_parts()[self.sequence - 1]

    def _store(self, value: Value) -> None:
        parts = self._literal_parts()
        parts[self.sequence - 1] = float(value)
        self.parts[self.sequence - 1] = float(value)
        self.couplings.set_coupling_value(self.first, self.second, _in_order(parts))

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
        held = float(self.couplings.get_coupling_value(self.first, self.second))
        if abs(held - total) > 1e-12 * max(abs(held), abs(total)):
            raise OpsUnsupportedError(
                "parallel conductors changed as a whole",
                f"{self.kind}({self.first}, {self.second}) holds {held!r}, not the sum "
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


class ThermalModelView:
    """A pycanha model's nodes, conductors, constants and arrays, by ESATAN name.

    ``conductor_parts`` gives the conductors of each pair the deck defined
    more than once, by ``(kind, node, node)``: their values in the deck's
    order, ``None`` for one given by a data-block expression (the reader's
    :attr:`~pycanha.io.ESATANReader.conductor_parts`).  pycanha's coupling
    keeps their sum; a block reads and writes each by its sequence number,
    as in ESATAN-TMS.  ``parallel`` lists such pairs whose values the view is
    not given: a block reading or writing one of them is refused.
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
    """

    def __init__(
        self,
        model: Any,
        *,
        arrays: Mapping[str, FArray] | None = None,
        control: MutableMapping[str, Value] | None = None,
        temperature_offset: float = 0.0,
        parallel: Iterable[tuple[str, int, int]] = (),
        labels: Mapping[int, str] | None = None,
        deck_temperatures: Mapping[int, float] | None = None,
        types: Mapping[str, FType] | None = None,
        name: str | None = None,
        user_node_entities: Mapping[str, FType] | None = None,
        conductor_parts: Mapping[tuple[str, int, int], Sequence[float | None]] | None = None,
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
        self.parallel = {(kind.upper(), *sorted((a, b))) for kind, a, b in parallel}
        self.conductor_parts: dict[tuple[str, int, int], list[float | None]] = {
            (kind.upper(), min(a, b), max(a, b)): [None if v is None else float(v) for v in values]
            for (kind, a, b), values in (conductor_parts or {}).items()
        }
        self.labels = dict(labels) if labels is not None else None
        self.types = {name.upper(): ftype for name, ftype in (types or {}).items()}
        self._deck_temperatures: dict[int, tuple[float, float]] = {}
        for number, deck in (deck_temperatures or {}).items():
            if self.tmm.nodes.is_node(number):
                held = float(self.tmm.nodes.get_T(number))
                self._deck_temperatures[number] = (float(deck), held)
        self._numbers: list[int] = []
        self._pairs: dict[str, set[tuple[int, int]]] = {}
        self._constant_names: dict[str, str] = {}
        self.refresh()

    def refresh(self) -> None:
        """Read the model's node numbers, conductor pairs and constant names again."""
        self._numbers = sorted(int(n) for n in self.tmm.nodes.node_numbers())
        self._pairs = {}
        for kind, attribute in _COUPLINGS.items():
            first, second, _ = getattr(self.tmm, attribute).to_arrays()
            self._pairs[kind] = {
                (min(int(a), int(b)), max(int(a), int(b)))
                for a, b in zip(first, second, strict=True)
            }
        parameters = self.tmm.parameters
        names = [n for n in parameters.data if not parameters.is_internal_parameter(n)]
        self._constant_names = {n: n for n in names}
        for name in names:
            self._constant_names.setdefault(name.upper(), name)

    # -- NodeTable -----------------------------------------------------------

    def node_numbers(self) -> list[int]:
        """Every node number of the model, ascending."""
        return list(self._numbers)

    def node_label(self, number: int) -> str | None:
        """The deck's label of a node (``""`` if it has none); ``None`` without labels."""
        if self.labels is None:
            return None
        return self.labels.get(number, "")

    # -- NodeStatus ----------------------------------------------------------

    def node_status(self, number: int) -> str:
        """``"D"`` for a diffusive node, ``"B"`` for a boundary node."""
        self._node_entity("T", number)  # an unknown node is an error
        node_type = self.tmm.nodes.get_type(number)
        return "B" if node_type == pcc.tmm.NodeType.BOUNDARY else "D"

    def set_node_status(self, number: int, status: str) -> None:
        """Make a node diffusive (``"D"``) or a boundary (``"B"``), keeping its values.

        This changes the network's structure; a solver set up before must be
        set up again (the model's ``structure_version`` tells).
        """
        self._node_entity("T", number)
        kinds = {"D": pcc.tmm.NodeType.DIFFUSIVE, "B": pcc.tmm.NodeType.BOUNDARY}
        self.tmm.nodes.set_type(number, kinds[status])

    # -- Network -------------------------------------------------------------

    def couplings(self, kind: str) -> list[tuple[int, int, float]]:
        """Every ``GL`` or ``GR`` conductor of the model as (node, node, value)."""
        attribute = _COUPLINGS.get(kind.upper())
        if attribute is None:
            raise OpsUnsupportedError(f"{kind} conductor", f"{kind} conductors are not held")
        first, second, values = getattr(self.tmm, attribute).to_arrays()
        return [(int(a), int(b), float(g)) for a, b, g in zip(first, second, values, strict=True)]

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
            return self._parameter(constant)
        array = self._array_names.get(key)
        return self.arrays[name] if name in self.arrays else self.arrays.get(array or "")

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
        position = bisect.bisect_left(self._numbers, base)
        if position == len(self._numbers) or self._numbers[position] != base:
            raise OpsRuntimeError(f"node {base} does not exist", code="OPS_UNKNOWN_NODE")
        target = position + int(args[0])
        if not 0 <= target < len(self._numbers):
            msg = f"{name}({args[0]}) is past the model's node numbers"
            raise OpsRuntimeError(msg, code="OPS_UNKNOWN_NODE")
        return self._node_entity(match.group(1).upper(), self._numbers[target])

    # -- helpers -------------------------------------------------------------

    def _node_entity(self, entity: str, number: int) -> NodeEntity:
        if entity in _NOT_HELD:
            raise OpsUnsupportedError(
                f"node entity {entity}", f"{entity}{number}: pycanha holds no {entity} of a node"
            )
        if not self.tmm.nodes.is_node(number):
            raise OpsRuntimeError(f"node {number} does not exist", code="OPS_UNKNOWN_NODE")
        if entity != "T":
            return NodeEntity(self.tmm.nodes, number, entity)
        return NodeEntity(
            self.tmm.nodes, number, "T", self.temperature_offset, self._deck_temperatures
        )

    def _of_node(self, name: str) -> Ref | None:
        """A name made of an entity and a node number (``T12``, ``L12``, a user
        entity, the identifier ``D12``); ``None`` for any other name."""
        match = _NODE_ENTITY_RE.fullmatch(name)
        if match is not None:
            entity, number = match.group(1).upper(), int(match.group(2))
            if entity == "L":
                return self._label(number)
            return self._node_entity(entity, number)
        identifier = _NODE_ID_RE.fullmatch(name)
        # A user entity the view declares as B or X keeps its name: X12 is its value at node 12.
        if identifier is not None and identifier.group(1).upper() not in self._user_entities:
            return self._node_id(name, int(identifier.group(2)))
        user = _USER_ENTITY_RE.fullmatch(name)
        if user is not None and user.group(1).upper() in self._user_entities:
            return self._user_entity(user.group(1).upper(), int(user.group(2)))
        return None

    def _user_entity(self, key: str, number: int) -> UserNodeEntity:
        if not self.tmm.nodes.is_node(number):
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
        internal = internal_number(self._numbers, number)
        if internal == 0:
            msg = f"{name}: node {number} does not exist"
            raise OpsRuntimeError(msg, code="OPS_UNKNOWN_NODE")
        return Constant(internal, FType.INTEGER)

    def _label(self, number: int) -> Constant:
        if self.labels is None:
            raise OpsUnsupportedError(
                "node entity L", f"L{number}: the model view holds no node labels"
            )
        if not self.tmm.nodes.is_node(number):
            raise OpsRuntimeError(f"node {number} does not exist", code="OPS_UNKNOWN_NODE")
        return Constant(self.labels.get(number, ""), FType.CHARACTER)

    def _conductor(self, kind: str, args: Sequence[Value]) -> Conductor:
        if len(args) not in (2, 3) or any(type_of(a) is not FType.INTEGER for a in args):
            msg = f"{kind}(n1, n2[, sequence]) takes INTEGER node numbers"
            raise OpsRuntimeError(msg, code="OPS_TYPE")
        first, second = int(args[0]), int(args[1])
        sequence = int(args[2]) if len(args) == 3 else 1
        pair = (min(first, second), max(first, second))
        parts = self.conductor_parts.get((kind, *pair))
        if parts is not None and pair in self._pairs[kind]:
            if not 1 <= sequence <= len(parts):
                msg = f"{kind}({first}, {second}, {sequence}): the pair has {len(parts)} conductors"
                raise OpsRuntimeError(msg, code="OPS_UNKNOWN_CONDUCTOR")
            couplings = getattr(self.tmm, _COUPLINGS[kind])
            return ConductorPart(couplings, kind, first, second, parts, sequence)
        if sequence < 1:
            msg = f"{kind}({first}, {second}, {sequence}): a sequence number starts at 1"
            raise OpsRuntimeError(msg, code="OPS_UNKNOWN_CONDUCTOR")
        if sequence != 1:
            raise OpsUnsupportedError(
                "conductor sequence number above 1",
                f"{kind}({first}, {second}, {sequence}): the view holds one conductor for the pair",
            )
        if (kind, *pair) in self.parallel:
            raise OpsUnsupportedError(
                "parallel conductors",
                f"{kind}({first}, {second}) is defined more than once; pycanha holds their sum",
            )
        if pair not in self._pairs[kind]:
            msg = f"{kind}({first}, {second}) does not exist"
            raise OpsRuntimeError(msg, code="OPS_UNKNOWN_CONDUCTOR")
        return Conductor(getattr(self.tmm, _COUPLINGS[kind]), kind, first, second)

    def _parameter(self, name: str) -> _Stored:
        parameters = self.tmm.parameters
        value = parameters.get_parameter(name)
        declared = self.types.get(name.upper())
        if declared is not None and not isinstance(value, str | bool):
            # Write back in the parameter's own Python type, or pycanha keeps
            # the old value.
            kind = type(value)

            def write(key: str, new: Value) -> None:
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
        return _Stored(name, ftype, length, self.control.get, self.control.__setitem__)
