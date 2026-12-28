"""A small model whose submodels repeat each other's node numbers, for the tests of the tools."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pycanha as pc
import pycanha.tmm as pm
from pycanha.tmm import keys

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Temperature of node 0 of each owner; node n is n kelvin above it, so that a value
#: read from the wrong one of the nodes with the same number shows.
BASE_T = {"": 290.0, "panel": 310.0, "box": 330.0}
#: The numbers every owner has: two diffusive nodes and a boundary one.
DIFFUSIVE = (1, 2)
BOUNDARY = 9


def key(model: pc.ThermalModel, owner: str, number: int) -> int:
    """The key of node ``number`` of submodel ``owner`` (``""`` for none)."""
    submodel = model.tmm.submodel_id(owner) if owner else keys.ROOT
    assert submodel is not None
    return keys.key(number, submodel)


def repeated_numbers(submodels: Sequence[str] = ("panel", "box")) -> pc.ThermalModel:
    """Nodes 1, 2 and 9 (boundary) of no submodel and of each of ``submodels``.

    Every owner is a chain 1 - 2 - 9 with a load on node 1, and the chains are not coupled.
    """
    model = pc.ThermalModel("repeated_numbers")
    tmm = model.tmm
    for owner in ("", *submodels):
        submodel = tmm.add_submodel(owner) if owner else keys.ROOT
        for number in (*DIFFUSIVE, BOUNDARY):
            node = pm.Node(number)
            if number == BOUNDARY:
                node.type = pm.NodeType.BOUNDARY
            node.T = BASE_T[owner] + number
            node.capacity = 50.0
            tmm.add_node(node, submodel=submodel)
        tmm.conductive_couplings.add_coupling(1, 2, 2.0, submodel_1=submodel, submodel_2=submodel)
        tmm.conductive_couplings.add_coupling(
            2, BOUNDARY, 1.0, submodel_1=submodel, submodel_2=submodel
        )
        tmm.nodes.set_qi(1, 10.0, submodel=submodel)
    return model


def temperatures(model: pc.ThermalModel) -> dict[str, float]:
    """The temperature of every node, named ``"1"`` or ``"panel:1"``."""
    return {keys.label(model, k): keys.get(model, "T", k) for k in keys.keys(model)}
