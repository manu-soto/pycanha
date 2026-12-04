"""Thermal nodes that a geometry model holds beside its shapes.

Some nodes have no surface: a lumped heater or equipment, an interface or a
boundary node -- ESATAN's ``NON_GEOMETRIC_THERMAL_NODE``.  There is no shape to
put in the scene tree, so a :class:`~pycanha.gmm.GeometryModel` keeps them in a
list of their own, :attr:`~pycanha.gmm.GeometryModel.non_geometric_nodes`, and
the conduction build adds each one to the network: a diffusive node with its
capacity and position and no area.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pycanha_core as pcc

__all__ = ["NonGeometricNode"]


@dataclass
class NonGeometricNode:
    """One thermal node with no geometry.

    Its capacity is ``volume`` x the bulk's density x specific heat when it has
    a bulk, and ``capacitance`` otherwise.  The bulk is held rather than its
    values, so one changed after the node was defined is followed.
    ``position`` is where the node is shown and reported; it carries no area.
    """

    name: str
    node_number: int
    capacitance: float = 0.0
    volume: float = 0.0
    bulk: pcc.gmm.BulkMaterial | None = None
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    label: str = ""

    def capacity(self) -> float:
        """Thermal capacity [J/K]."""
        if self.bulk is not None:
            return self.volume * self.bulk.density * self.bulk.specific_heat
        return self.capacitance
