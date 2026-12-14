"""Lumped solids a geometry model holds beside its shapes.

A lumped-parameter solid (ESATAN's ``SOLID_RECTANGLE_POINTS`` /
``SOLID_CYLINDER_POINTS``) is cut into cells, each a *volume* node with the
cell's capacity and no area, and gives one *surface* node per cell face on its
boundary, with the face's area and no capacity.  The surface nodes are shells in
the scene tree, which radiate; the volume nodes have no surface, so a
:class:`~pycanha.gmm.GeometryModel` keeps them, with the conductors that join
them, in :attr:`~pycanha.gmm.GeometryModel.lumped_solids`, and the conduction
build adds both.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pycanha_core as pcc

__all__ = ["LumpedSolid", "VolumeNode"]


@dataclass(frozen=True)
class VolumeNode:
    """One volume node of a lumped solid: its number, volume and position."""

    node_number: int
    volume: float
    position: tuple[float, float, float]


@dataclass
class LumpedSolid:
    """The volume nodes of one lumped solid, and the conductors of all its nodes.

    Each conductor is ``(node, node, area / length)``; the build multiplies the
    geometric factor by the bulk's conductivity, and a volume node's capacity is
    its volume times the bulk's density and specific heat.  The bulk is held
    rather than its values, so one changed after the solid was read is followed.
    """

    name: str
    bulk: pcc.gmm.BulkMaterial
    volume_nodes: list[VolumeNode] = field(default_factory=list)
    links: list[tuple[int, int, float]] = field(default_factory=list)
