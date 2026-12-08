"""The volume nodes and conductors of the lumped solids a geometry model holds.

The surface nodes of a lumped solid are shells in the scene tree, built by the
core like any other; what the scene cannot hold -- the volume nodes and the
conductors between a solid's nodes -- is added here, after the core build.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

import numpy as np

__all__ = ["add_lumped_solids"]


def add_lumped_solids(model: Any, initial_temperature: float = 0.0) -> int:
    """Add the gmm's lumped solids' volume nodes and conductors; return the nodes added.

    A volume node is a diffusive node with the cell's volume times the bulk's
    density and specific heat, at the cell's middle, with no area; a conductor
    is the bulk's conductivity times its area over its length.  A conductor
    two nodes already share is added to.  A number the network already has
    raises :class:`ValueError`.
    """
    solids = getattr(model.gmm, "lumped_solids", ())
    if not solids:
        return 0
    node_type = import_module("pycanha_core").tmm.Node
    merge = import_module("pycanha_core").tmm.CouplingMerge.SUM
    added = 0
    for solid in solids:
        density, specific_heat = solid.bulk.density, solid.bulk.specific_heat
        for volume_node in solid.volume_nodes:
            if model.tmm.nodes.is_node(volume_node.node_number):
                msg = (
                    f"the volume node {volume_node.node_number} of '{solid.name}' has a number "
                    "the network already has"
                )
                raise ValueError(msg)
            node = node_type(volume_node.node_number)
            node.T = initial_temperature
            node.C = volume_node.volume * density * specific_heat
            node.fx, node.fy, node.fz = volume_node.position
            model.tmm.add_node(node)
            added += 1
        if solid.links:
            first, second, factors = zip(*solid.links, strict=True)
            model.tmm.conductive_couplings.add_couplings(
                np.asarray(first, dtype=np.int64),
                np.asarray(second, dtype=np.int64),
                np.asarray(factors, dtype=np.float64) * solid.bulk.conductivity,
                merge=merge,
            )
    return added
