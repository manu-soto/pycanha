"""Edge joints a geometry model holds beside its shapes.

Two shells that touch along an edge are not joined by the conduction build,
which links the face pairs of one shell only.  A *fused edge interface* names
the two shells and the stretch of the shared edge to join, as ESATAN's
``DEFINE_CONDUCTIVE_INTERFACE(connect_type = "FUSED")`` does; a
:class:`~pycanha.gmm.GeometryModel` keeps them in
:attr:`~pycanha.gmm.GeometryModel.edge_interfaces`, and the conduction build
adds one conductor per pair of edge cells whose edge segments overlap.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["EdgeInterface"]


@dataclass(frozen=True)
class EdgeInterface:
    """A fused joint between two shells along a stretch of a shared edge.

    ``first`` and ``second`` are the names of the two shells in the model;
    ``start`` and ``end`` bound the stretch, in the frame of ``first``.
    """

    name: str
    first: str
    second: str
    start: tuple[float, float, float]
    end: tuple[float, float, float]
