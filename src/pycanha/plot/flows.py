"""The heat between groups of nodes as arrows over the geometry.

:mod:`pycanha.flows` says what goes from one group to another; this module says
where that is drawn. Each group has an *anchor*: the centre of one of its own
faces, the one nearest to the middle of them all, so an arrow starts and ends on
the geometry even where a group encloses another. Two groups at the same place,
such as the two sides of a panel, are drawn a little apart from it. A group
without geometry, such as space, is given a place over the model.

Nothing here imports Qt: the anchors and the arrows are plain numpy, and are what
the tests assert on.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import pyvista as pv
from scipy.spatial import KDTree

from .. import _tables
from .properties import FaceProperty

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    import numpy.typing as npt

    from ..flows import Flow, FlowTable, GroupedNetwork
    from .scene import Scene

#: Key of the color-by option that shows which group each face is of.
GROUP_KEY = "node_group"

#: What each kind of flow is called, in the order they are offered.
KIND_LABELS = {
    "total": "All the heat",
    "conductive": "Conduction (GL)",
    "radiative": "Radiation (GR)",
    "one_way": "One-way (GF)",
}

#: The most arrows drawn when no flow is chosen: more of them hide each other.
MOST_ARROWS = 12

#: Radius of the thinnest and of the thickest arrow, as a fraction of the model size.
_THINNEST = 0.002
_THICKEST = 0.007
#: The tip of an arrow against its shaft: how much wider, and how long in its own width.
_TIP_WIDTH = 2.5
_TIP_LENGTH = 1.5
#: The longest a tip may be, as a fraction of its arrow.
_MOST_TIP = 0.4
#: The groups without geometry go on an arc over the model: the direction of its middle,
#: tilted for the arrow to space not to be a point when seen from above, and the one the
#: arc opens to. Both show in full in the view the window opens with.
_OVER = np.array([-0.25, -0.25, np.sqrt(1.0 - 2.0 * 0.25**2)])
_ALONG = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
#: The widest angle between two of them, seen from the middle of the model, and that of
#: the whole arc.
_APART = np.pi / 6.0
_ARC = 2.0 * np.pi / 3.0
#: How far from each other two groups at the same place are drawn, as a fraction of the
#: model size, and how near they have to be to be there.
_SPLIT = 0.12
_SAME = 1e-6
#: The two flows between the same two groups: how far each goes from the straight line,
#: and where along it its label is, as fractions of its length.
_ASIDE = 0.05
_LABELS = (0.35, 0.65)

#: What an arrow needs around its ends, as a fraction of the model size.
WIDEST = _THICKEST * _TIP_WIDTH


@dataclass(frozen=True)
class Arrow:
    """One flow as drawn: from where to where the heat goes, and how much [W]."""

    first: str
    second: str
    start: npt.NDArray[np.float64]
    end: npt.NDArray[np.float64]
    watts: float
    #: How far along the arrow its label is, from 0 to 1.
    along: float = 0.5

    @property
    def label_point(self) -> npt.NDArray[np.float64]:
        """Where the label goes."""
        return self.start + self.along * (self.end - self.start)

    @property
    def label(self) -> str:
        """The heat, as the label says it."""
        return f"{_tables.short(self.watts, 3)} W"


def group_property(network: GroupedNetwork, scene: Scene) -> FaceProperty:
    """The group of the node of every face, as a color-by option."""
    return FaceProperty(
        GROUP_KEY,
        "Node group",
        np.where(scene.face_nodes >= 0, network.group_of(scene.face_nodes), -1),
        categorical=True,
        categories=dict(enumerate(network.names)),
    )


def model_size(scene: Scene) -> tuple[npt.NDArray[np.float64], float]:
    """The middle of the bounding box of the geometry and the length of its diagonal."""
    if scene.n_cells == 0:
        return np.zeros(3), 0.0
    points = scene.points[np.unique(scene.triangles)].astype(np.float64)
    low, high = points.min(axis=0), points.max(axis=0)
    return (low + high) / 2.0, float(np.linalg.norm(high - low))


def anchors(scene: Scene, face_groups: npt.ArrayLike, count: int) -> npt.NDArray[np.float64]:
    """Where the arrows of each of ``count`` groups start and end, ``(count, 3)``.

    ``face_groups`` is the group of every face of the mesh, ``-1`` for none. The groups
    without a face go on an arc over the model, as far from its middle as the corners
    of its bounding box, which is what the camera frames. Those whose faces are at the
    same place, such as the two sides of a panel, are moved apart along its normal, each
    to its own side.
    """
    groups = np.asarray(face_groups, dtype=np.int64)
    middle, size = model_size(scene)
    found = np.full((count, 3), np.nan)
    corners = scene.points[scene.triangles].astype(np.float64)
    edges = corners[:, 1:] - corners[:, :1]
    normals = np.cross(edges[:, 0], edges[:, 1]) / 2.0
    areas = np.linalg.norm(normals, axis=1)
    # The sums over the triangles of each face: of their areas, of area times centre and of
    # area times normal, which looks out of the side the face is of.
    moments = np.column_stack([areas, areas[:, None] * corners.mean(axis=1), normals])
    faces = np.column_stack(
        [np.bincount(scene.face_ids, weights=one, minlength=len(groups)) for one in moments.T]
    )
    looks = np.zeros((count, 3))
    order = np.argsort(groups, kind="stable")
    order = order[faces[order, 0] > 0.0]
    ends = np.searchsorted(groups[order], np.arange(count + 1))
    for group in np.flatnonzero(np.diff(ends)).tolist():
        mine = faces[order[ends[group] : ends[group + 1]]]
        centres = mine[:, 1:4] / mine[:, :1]
        mean = mine[:, 1:4].sum(axis=0) / mine[:, 0].sum()
        nearest = np.argmin(np.linalg.norm(centres - mean, axis=1))
        found[group], looks[group] = centres[nearest], mine[nearest, 4:]
    placed = np.isfinite(found[:, 0])
    found[placed] = _apart(found[placed], looks[placed], size)
    outside = np.flatnonzero(~placed)
    if len(outside):
        step = min(_APART, _ARC / max(len(outside) - 1, 1))
        angles = (np.arange(len(outside)) - (len(outside) - 1) / 2.0) * step
        arc = np.cos(angles)[:, None] * _OVER + np.sin(angles)[:, None] * _ALONG
        found[outside] = middle + size / 2.0 * arc
    return found


def _apart(
    places: npt.NDArray[np.float64], looks: npt.NDArray[np.float64], size: float
) -> npt.NDArray[np.float64]:
    """Those of ``places`` that are the same moved along the way the first of them looks."""
    moved = places.copy()
    near = KDTree(places).query_ball_point(places, _SAME * size) if len(places) else []
    for place, others in enumerate(near):
        if len(others) == 1:
            continue
        same = sorted(others)
        way = looks[same[0]]
        # A face that goes all the way round, such as one of a whole sphere, looks nowhere.
        round_it = np.linalg.norm(way) <= _SAME * size**2
        way = np.array([0.0, 0.0, 1.0]) if round_it else way / np.linalg.norm(way)
        # Those that look the same way as the first go before those that look the other way.
        same.sort(key=lambda other: looks[other] @ way < 0.0)
        moved[place] += ((len(same) - 1) / 2.0 - same.index(place)) * _SPLIT * size * way
    return moved


def arrows(
    table: FlowTable,
    places: npt.NDArray[np.float64],
    *,
    kind: str = "total",
    pairs: Collection[tuple[str, str]] = (),
) -> list[Arrow]:
    """The arrows of a table, the largest flow first, each the way its heat goes.

    ``places`` are the :func:`anchors` of its groups. ``pairs`` are the rows to draw;
    without them, or when the table has none of them, the :data:`MOST_ARROWS` largest.
    The two flows of a pair with one-way couplings both ways go side by side.
    """
    index = {name: i for i, name in enumerate(table.groups)}
    chosen = [row for row in table if (row.first, row.second) in pairs]
    found = []
    for row in chosen or table:
        watts = watts_of(row, kind)
        ends = (row.first, row.second) if watts > 0.0 else (row.second, row.first)
        start, end = (places[index[name]] for name in ends)
        if np.isfinite(watts) and watts != 0.0 and not np.array_equal(start, end):
            found.append(Arrow(*ends, start, end, abs(watts)))
    found.sort(key=lambda arrow: -arrow.watts)
    return _side_by_side(found if chosen else found[:MOST_ARROWS])


def _side_by_side(drawn: list[Arrow]) -> list[Arrow]:
    """The same arrows, the two between the same groups moved to either side of their line."""
    count = Counter(frozenset((arrow.first, arrow.second)) for arrow in drawn)
    moved = []
    seen = set()
    for arrow in drawn:
        pair = frozenset((arrow.first, arrow.second))
        if count[pair] == 1:
            moved.append(arrow)
            continue
        # Measured from the same end for both, whichever way each goes.
        forward = arrow.first == min(pair)
        line = (arrow.end - arrow.start) * (1.0 if forward else -1.0)
        across = np.cross(line, np.eye(3)[np.argmin(np.abs(line))])
        across *= np.linalg.norm(line) / np.linalg.norm(across)
        second = pair in seen
        seen.add(pair)
        shift = _ASIDE * across * (1.0 if second else -1.0)
        along = _LABELS[int(second)]
        moved.append(
            replace(
                arrow,
                start=arrow.start + shift,
                end=arrow.end + shift,
                along=along if forward else 1.0 - along,
            )
        )
    return moved


def watts_of(row: Flow, kind: str) -> float:
    """The heat [W] of one kind, a key of :data:`KIND_LABELS`, in a row of a table."""
    return float(getattr(row, kind))


def arrow_polydata(drawn: Sequence[Arrow], size: float) -> pv.PolyData:
    """One dataset with every arrow, as thick as its heat is large.

    ``size`` is that of the model (:func:`model_size`), which the widths are fractions of.
    """
    most = max((arrow.watts for arrow in drawn), default=0.0)
    parts = []
    for arrow in drawn:
        length = float(np.linalg.norm(arrow.end - arrow.start))
        radius = size * (_THINNEST + (_THICKEST - _THINNEST) * arrow.watts / most)
        tip = min(_TIP_LENGTH * 2.0 * radius * _TIP_WIDTH, _MOST_TIP * length)
        # pyvista takes the widths of an arrow in units of its length.
        parts.append(
            pv.Arrow(
                start=arrow.start,
                direction=arrow.end - arrow.start,
                tip_length=tip / length,
                tip_radius=radius * _TIP_WIDTH / length,
                shaft_radius=radius / length,
                scale=length,
            )
        )
    return parts[0].append_polydata(*parts[1:]) if parts else pv.PolyData()
