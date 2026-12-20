"""What a geometry model holds beside its scene, with array-like coercion.

Nodes without geometry, fused edge interfaces and lumped solids are the core's
own types (the conduction build adds them to the network, see
:mod:`pycanha.conduction`); these subclasses only accept tuples and lists for
their points, as :mod:`pycanha.gmm.primitives` does for the primitives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pycanha_core as pcc

from ._convert import as_point

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt


class NonGeometricNode(pcc.gmm.NonGeometricNode):
    """A thermal node with no geometry (ESATAN's NON_GEOMETRIC_THERMAL_NODE).

    Its capacity is ``volume`` x the bulk's density x specific heat when it
    has a ``bulk``, ``capacitance`` otherwise; the build adds it as a
    diffusive node at ``position``, with no area.
    """

    def __init__(
        self,
        name: str,
        node_number: int,
        *,
        capacitance: float = 0.0,
        volume: float = 0.0,
        bulk: pcc.gmm.BulkMaterial | None = None,
        position: npt.ArrayLike = (0.0, 0.0, 0.0),
        label: str = "",
    ) -> None:
        super().__init__(name, node_number, capacitance, volume, bulk, as_point(position), label)


class EdgeInterface(pcc.gmm.EdgeInterface):
    """A fused joint between two items along the stretch ``start`` - ``end``.

    The stretch is given in the frame of the item named ``first``.
    """

    def __init__(
        self, name: str, first: str, second: str, start: npt.ArrayLike, end: npt.ArrayLike
    ) -> None:
        super().__init__(name, first, second, as_point(start), as_point(end))


class LumpedSolid(pcc.gmm.LumpedSolid):
    """A lumped-parameter box or solid cylinder cut into cells.

    Built with :meth:`box` or :meth:`cylinder`, which return the core's
    solid.
    """

    @staticmethod
    def box(
        name: str,
        corner: npt.ArrayLike,
        end_1: npt.ArrayLike,
        end_2: npt.ArrayLike,
        end_3: npt.ArrayLike,
        cells: Sequence[int],
        first_node: int,
        node_step: int,
        bulk: pcc.gmm.BulkMaterial,
    ) -> pcc.gmm.LumpedSolid:
        """A box from one corner and the ends of its three edges from it."""
        return pcc.gmm.LumpedSolid.box(
            name,
            as_point(corner),
            as_point(end_1),
            as_point(end_2),
            as_point(end_3),
            cells,
            first_node,
            node_step,
            bulk,
        )

    @staticmethod
    def cylinder(
        name: str,
        base_centre: npt.ArrayLike,
        top_centre: npt.ArrayLike,
        radius_point: npt.ArrayLike,
        cells: Sequence[int],
        first_node: int,
        node_step: int,
        bulk: pcc.gmm.BulkMaterial,
        end_point: npt.ArrayLike | None = None,
    ) -> pcc.gmm.LumpedSolid:
        """A solid cylinder, or a sector of one when ``end_point`` is given."""
        return pcc.gmm.LumpedSolid.cylinder(
            name,
            as_point(base_centre),
            as_point(top_centre),
            as_point(radius_point),
            cells,
            first_node,
            node_step,
            bulk,
            None if end_point is None else as_point(end_point),
        )
