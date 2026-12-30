"""Nodes by key, for code that works on models with submodels.

pycanha-core identifies a node by its number and its submodel (``tmm.add_submodel``),
and holds the pair as one 64-bit key (:func:`pycanha.tmm.node_key_make`): the number itself
for a node of ROOT, so a model without submodels keeps plain node numbers.  A model with
nodes in submodels refuses the functions that answer with numbers alone
(``nodes.node_numbers()``, ``couplings.to_arrays()``), because two nodes may share a
number; the functions here answer with keys instead, and read or write a node's values
from its key.  On a model without submodels every key is the node's number.
"""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import ArrayLike, NDArray

__all__ = [
    "ROOT",
    "column_labels",
    "columns",
    "coupling_keys",
    "coupling_values",
    "diffusive",
    "get",
    "get_values",
    "is_node",
    "key",
    "keys",
    "label",
    "node_type",
    "number",
    "one_way_couplings",
    "parse",
    "set_value",
    "set_values",
    "split",
    "split_arrays",
    "submodel",
]

#: The submodel of every node a model was given without one.
ROOT = 0
# key(s, n) = s * 2**48 + n + 2**47 for a named submodel s (pycanha-core, submodels.hpp).
_SUBMODEL_BASE = 2**48
_NUMBER_BIAS = 2**47


def key(number: int, submodel: int = ROOT) -> int:
    """The key of node ``number`` of ``submodel`` (``number`` itself for ROOT)."""
    return int(pcc.tmm.node_key_make(number, submodel))


def number(node_key: int) -> int:
    """The node number a key holds."""
    return int(pcc.tmm.node_key_number(node_key))


def submodel(node_key: int) -> int:
    """The submodel a key holds (0 for ROOT)."""
    return int(pcc.tmm.node_key_submodel(node_key))


def split(node_key: int) -> tuple[int, int]:
    """(number, submodel) of a key."""
    return number(node_key), submodel(node_key)


def keys(nodes: Any) -> list[int]:
    """The key of every node of ``nodes`` (a Nodes, a model or a ThermalModel), internal order."""
    return [int(k) for k in _nodes(nodes).node_keys()]


def diffusive(nodes: Any) -> list[int]:
    """The key of every diffusive node, internal order: the rows of the core's derivatives."""
    # The internal order is every diffusive node, then every boundary node.
    store = _nodes(nodes)
    return [int(k) for k in store.node_keys()[: int(store.num_diff_nodes)]]


def is_node(nodes: Any, node_key: int) -> bool:
    """Whether the node with this key exists."""
    node_number, node_submodel = split(node_key)
    store = _nodes(nodes)
    if node_submodel == ROOT:
        return bool(store.is_node(node_number))
    return bool(store.is_node(node_number, submodel=node_submodel))


def get(nodes: Any, attribute: str, node_key: int) -> float:
    """A value of a node by key: ``attribute`` is the getter's suffix (``"T"``, ``"qi"``...)."""
    getter = getattr(_nodes(nodes), f"get_{attribute}")
    node_number, node_submodel = split(node_key)
    if node_submodel == ROOT:
        return float(getter(node_number))
    return float(getter(node_number, submodel=node_submodel))


def node_type(nodes: Any, node_key: int) -> Any:
    """The type of a node by key (a ``NodeType``)."""
    store = _nodes(nodes)
    node_number, node_submodel = split(node_key)
    if node_submodel == ROOT:
        return store.get_type(node_number)
    return store.get_type(node_number, submodel=node_submodel)


def set_value(nodes: Any, attribute: str, node_key: int, value: float) -> bool:
    """Set a value of a node by key; False when the node does not exist."""
    setter = getattr(_nodes(nodes), f"set_{attribute}")
    node_number, node_submodel = split(node_key)
    if node_submodel == ROOT:
        return bool(setter(node_number, value))
    return bool(setter(node_number, value, submodel=node_submodel))


def split_arrays(node_keys: ArrayLike) -> tuple[NDArray[np.int64], NDArray[np.uint16]]:
    """(numbers, submodels) of an array of keys."""
    k = np.array(node_keys, dtype=np.int64).reshape(-1)
    named = k >= _SUBMODEL_BASE
    if not named.any():
        return k, np.full(len(k), ROOT, dtype=np.uint16)
    numbers = np.where(named, k % _SUBMODEL_BASE - _NUMBER_BIAS, k)
    submodels = np.where(named, k // _SUBMODEL_BASE, ROOT)
    return numbers.astype(np.int64), submodels.astype(np.uint16)


def get_values(
    nodes: Any, attribute: pcc.tmm.NodeAttribute, node_keys: ArrayLike
) -> NDArray[np.float64]:
    """One attribute of many nodes by key, in one call; NaN for a node that does not exist."""
    numbers, submodels = split_arrays(node_keys)
    values = _nodes(nodes).get_values(attribute, numbers, submodel=submodels)
    return np.asarray(values, dtype=np.float64)


def set_values(
    nodes: Any, attribute: pcc.tmm.NodeAttribute, node_keys: ArrayLike, values: ArrayLike
) -> pcc.tmm.BulkReport:
    """Set one attribute of many nodes by key, in one call; the report counts the unknown nodes."""
    numbers, submodels = split_arrays(node_keys)
    new = np.ascontiguousarray(values, dtype=np.float64)
    report: pcc.tmm.BulkReport = _nodes(nodes).set_values(
        attribute, numbers, new, submodel=submodels
    )
    return report


def label(model: Any, node_key: int) -> str:
    """A node as pycanha-core writes it: ``"12"`` for ROOT, ``"panel:12"`` for a submodel's,
    ``"#7:12"`` for a submodel id the model does not have."""
    node_number, node_submodel = split(node_key)
    if node_submodel == ROOT:
        return str(node_number)
    try:
        name = _tmm(model).submodel_name(node_submodel)
    except ValueError:
        name = f"#{node_submodel}"
    return f"{name}:{node_number}"


def parse(model: Any, text: str) -> int | None:
    """The key of a node written ``"12"`` or ``"panel:12"``; None for an unknown submodel."""
    head, _, tail = text.strip().rpartition(":")
    if not head:
        return int(tail)
    found = _tmm(model).submodel_id(head.strip())
    return None if found is None else key(int(tail), int(found))


def coupling_keys(couplings: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every coupling of ``couplings`` as (key_1, key_2, values) arrays, in internal order."""
    first, second, values, sub_1, sub_2 = couplings.to_arrays_sm()
    return _keys_of(first, sub_1), _keys_of(second, sub_2), np.asarray(values, dtype=np.float64)


def coupling_values(couplings: Any) -> NDArray[np.float64]:
    """The value of every coupling of ``couplings`` in the order of :func:`coupling_keys`,
    without going through their nodes."""
    matrices, block = couplings.matrices(), pcc.tmm.CouplingBlock
    return np.concatenate([matrices.sparse(b).data for b in (block.DD, block.DB, block.BB)])


def one_way_couplings(model: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every one-way coupling of a model as (upstream key, downstream key, values) arrays.

    None for a pycanha-core without them.  They join nodes of no submodel, whose key is
    their number.
    """
    tmm = _tmm(model)
    store = getattr(tmm, "one_way_couplings", None)
    if store is None or store.num_couplings == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0)
    if not tmm.nodes.has_submodel_nodes():
        first, second, values = store.to_arrays()
        return np.asarray(first), np.asarray(second), np.asarray(values, dtype=np.float64)
    # The core lists them only in a model without submodels: look for them pair by pair.
    plain = [k for k in keys(tmm) if submodel(k) == ROOT]
    pairs = (
        (up, down)
        for up in plain
        for down in plain
        if up != down and store.coupling_exists(up, down)
    )
    found = list(islice(pairs, int(store.num_couplings)))
    ends = np.array(found, dtype=np.int64).reshape(-1, 2)
    sums = [float(store.get_coupling_value(up, down)) for up, down in found]
    return ends[:, 0], ends[:, 1], np.array(sums, dtype=np.float64)


def columns(data_model: Any) -> np.ndarray:
    """The key of each column of a solver's output (a ``DataModel``), in column order.

    The submodel ids are those of the model the data came from at the time of the solve.
    """
    numbers = np.asarray(data_model.node_numbers, dtype=np.int64)
    submodels = getattr(data_model, "node_submodels", None)
    if submodels is None or len(submodels) != len(numbers):
        return numbers
    return _keys_of(numbers, submodels)


def column_labels(data_model: Any) -> list[str]:
    """Each column of a ``DataModel`` written ``"12"`` or ``"panel:12"``, with the submodel
    names stored with the data (they stay right after a later rename)."""
    numbers = [int(n) for n in data_model.node_numbers]
    submodels = [int(s) for s in getattr(data_model, "node_submodels", ())]
    submodels = submodels or [ROOT] * len(numbers)
    names = list(getattr(data_model, "submodel_names", ()))
    return [
        str(n) if s == ROOT else f"{names[s] if s < len(names) else s}:{n}"
        for n, s in zip(numbers, submodels, strict=True)
    ]


def _keys_of(numbers: Iterable[int], submodels: Iterable[int]) -> np.ndarray:
    n = np.asarray(numbers, dtype=np.int64)
    s = np.asarray(submodels, dtype=np.int64)
    return np.where(s == ROOT, n, s * _SUBMODEL_BASE + n + _NUMBER_BIAS)


def _tmm(model: Any) -> Any:
    return model.tmm if hasattr(model, "tmm") else model


def _nodes(model: Any) -> Any:
    tmm = _tmm(model)
    return tmm.nodes if hasattr(tmm, "nodes") else tmm
