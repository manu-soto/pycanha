"""Direct and reflected sunlight on the spacecraft over a time line.

On a rigid spacecraft the absorbed sunlight depends on one thing that changes
along an orbit: the direction the light comes from in the body frame. Its
strength (the solar constant) and the share that gets past the planet (the
sunlit fraction) only scale it. So a ray trace is needed per *distinct* body
direction, not per position: a spacecraft that points a body axis at the Sun
sees it from one direction for the whole orbit, give or take the orbit's
parallax, and a second orbit with the same attitude needs no new trace.

:class:`Sunlight` keeps the traced directions and their results, and turns a
:class:`~pycanha.orbit.Timeline` into loads per node,
``Q(t) = sunlit_fraction(t) * solar_constant(t) * q(direction(t))``, where
``q`` is what one trace at unit irradiance gives. The trace itself is any
function of the direction (a :class:`SunlightTracer`); :class:`SceneTracer`
is one on a radiative scene.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from ._geometry import unit
from .loads import NodeLoads, TabledColumns, TabledShares, _face_groups, _FaceGroups

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from ..radiative import RadiativeScene, TraceSettings
    from .timeline import Timeline

__all__ = ["SceneTracer", "SunSchedule", "Sunlight", "SunlightTracer"]

#: Directions closer than this [rad] count as the same direction (round-off of the attitude).
_SAME_DIRECTION_RAD = 1e-9
_NEIGHBOURS = tuple(product((-1, 0, 1), repeat=3))
#: Columns of a material table's properties: absorptivity, specular reflectance, transmissivity.
_SOLAR_PROPERTIES = slice(3, 6)


class SunlightTracer(Protocol):
    """Absorbed sunlight per node for one Sun direction.

    Called with the unit vector from the spacecraft towards the Sun in the
    body frame, it returns the power [W] each node absorbs, directly and after
    reflections, under an irradiance of 1 W/m^2 -- one value per node, in a
    fixed node order. A tracer with an attribute ``tabled``
    (:class:`~pycanha.orbit.TabledColumns`, or ``None``) returns after them
    one value per tabled column: what the faces of that column absorbed.

    A tracer whose powers depend on something that may change between two
    calls, as the coatings of a scene do, has a method ``state()`` that
    returns it as bytes. :class:`Sunlight` traces again what it traced in
    another state.
    """

    def __call__(self, direction: NDArray[np.float64], /) -> ArrayLike:
        """Power per node at unit irradiance."""
        ...


@dataclass(frozen=True, eq=False, kw_only=True)
class SceneTracer:
    """A :class:`SunlightTracer` on a radiative scene that holds the spacecraft only.

    ``face_nodes`` gives the node number of each scene face (for a thermal
    model, ``model.gmm.mesh.node_numbers``), negative to leave a face out; a
    node of a submodel goes by its key (:func:`pycanha.tmm.keys.key`).
    Each call traces one fresh snapshot at 1 W/m^2 with ``settings`` and sums
    the faces' total (direct plus reflected) power per node, in the order of
    :attr:`nodes`. ``settings`` is read at every call: change it only before a
    :class:`Sunlight` starts its cache, so that all its traces share it. With
    ``solar_diffuse`` at ``TALLY`` a trace leaves the light reflected
    diffusely for ``absorb_diffuse_sources``, so a call is refused.

    Faces whose material names a solar absorptivity table (the scene's
    ``materials().absorptivity_solar_tables``) are also summed per node and
    table into :attr:`tabled`, returned after the nodes, so that the loads
    can follow the temperature (:meth:`~pycanha.orbit.NodeLoads.rescaled`,
    :meth:`~pycanha.orbit.OrbitalLoads.write`). Their traced values are
    read here once: a call after ``update_materials`` changed them is
    refused, since its shares would be scaled from the old values (trace
    again with a new tracer and a new :class:`Sunlight`). After any other
    change of the solar properties, :class:`Sunlight` traces again by itself.
    """

    scene: RadiativeScene
    settings: TraceSettings
    face_nodes: NDArray[np.integer[Any]]
    nodes: NDArray[np.int64] = field(init=False)
    tabled: TabledColumns | None = field(init=False)
    _keep: NDArray[np.bool_] = field(init=False, repr=False)
    _column: NDArray[np.intp] = field(init=False, repr=False)
    _tabled_faces: NDArray[np.intp] = field(init=False, repr=False)
    _tabled_column: NDArray[np.intp] = field(init=False, repr=False)
    _groups: _FaceGroups = field(init=False, repr=False)

    def __post_init__(self) -> None:
        faces = np.array(self.face_nodes, dtype=np.int64).reshape(-1)
        scene_faces = int(self.scene.num_faces())
        if scene_faces != faces.size:
            msg = f"face_nodes has {faces.size} entries for a scene of {scene_faces} faces"
            raise ValueError(msg)
        keep = faces >= 0
        nodes = np.unique(faces[keep])
        read = getattr(self.scene, "materials", None)
        groups = _face_groups(None if read is None else read(), faces, "solar")
        tabled, tabled_faces, tabled_column = groups.columns, groups.faces, groups.column
        for name, value in (
            ("face_nodes", faces),
            ("nodes", nodes),
            ("_keep", keep),
            ("_column", np.searchsorted(nodes, faces[keep])),
            ("_tabled_faces", tabled_faces),
            ("_tabled_column", tabled_column),
        ):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "tabled", tabled)
        object.__setattr__(self, "_groups", groups)

    def state(self) -> bytes:
        """The solar properties the scene has now, on which its powers depend."""
        read = getattr(self.scene, "materials", None)
        if read is None:
            return b""
        solar = np.asarray(read().properties, dtype=np.float32)[:, _SOLAR_PROPERTIES]
        return solar.tobytes()

    def __call__(self, direction: NDArray[np.float64], /) -> NDArray[np.float64]:
        """Power per node [W] at 1 W/m^2 from ``direction`` (body frame, towards the Sun)."""
        from pycanha import radiative  # noqa: PLC0415 - the GPU engine is loaded on first use

        if self.tabled is not None and not self._groups.unchanged(self.scene.materials()):
            msg = (
                "the scene's tabled solar absorptivities changed since this tracer was built "
                "(update_materials): its loads would be scaled from the old ones. Build a new "
                "SceneTracer, and a new Sunlight, for the new absorptivities"
            )
            raise ValueError(msg)
        if self.settings.solar_diffuse == radiative.SolarDiffuse.TALLY:
            msg = (
                "settings.solar_diffuse is TALLY, which leaves the light reflected diffusely out "
                "of the traced power: its loads would lack it. Set it to TRACE"
            )
            raise ValueError(msg)
        toward_craft = -np.asarray(direction, dtype=np.float64)
        accumulator = radiative.SolarAccumulator(self.scene)
        snapshot = radiative.SolarState(toward_craft, 1.0)
        self.scene.accumulate_solar(snapshot, accumulator, self.settings)
        total = np.asarray(accumulator.result().total, dtype=np.float64)
        per_node = np.bincount(self._column, total[self._keep], minlength=self.nodes.size)
        if self.tabled is None:
            return np.asarray(per_node, dtype=np.float64)
        per_column = np.bincount(
            self._tabled_column, total[self._tabled_faces], minlength=len(self.tabled)
        )
        return np.concatenate([per_node, per_column]).astype(np.float64)


@dataclass(frozen=True, eq=False, kw_only=True)
class SunSchedule:
    """Which traced direction each position uses, and with what irradiance.

    ``index[k]`` is the row of :attr:`Sunlight.directions` used at position
    ``k``, or -1 where no sunlight arrives; ``irradiance[k]`` is the sunlit
    fraction times the solar constant [W/m^2]; ``new_traces`` counts the
    traces this time line added.
    """

    index: NDArray[np.int64]
    irradiance: NDArray[np.float64]
    new_traces: int


class Sunlight:
    """Sunlight loads with a cache of traced Sun directions.

    ``tracer`` gives the absorbed power per node at unit irradiance for one
    direction; ``nodes`` are the node numbers of its values (taken from
    ``tracer.nodes`` when not given). Directions within ``reuse_angle`` [deg]
    of one already traced reuse its result instead of tracing again; 0 reuses
    only directions equal to round-off (1e-9 rad). On a lit face the error of a
    reuse is at most about the angle (in radians) times the face's irradiance,
    more where a shadow edge moves: the default 0.01 degrees bounds it to
    1.7e-4 of the irradiance and lets a craft pointed at the Sun in a low orbit,
    whose body sees the Sun's light turn by the orbit's parallax (about 5e-5
    rad), use one trace per orbit.

    Once the scene of a :class:`SceneTracer` has other solar properties
    (``update_materials``), no direction traced before is reused: the next
    loads are those of the new coatings. After moving a part of the scene,
    build a new :class:`Sunlight`.
    """

    def __init__(
        self,
        tracer: SunlightTracer,
        *,
        nodes: ArrayLike | None = None,
        reuse_angle: float = 0.01,
    ) -> None:
        if not (math.isfinite(reuse_angle) and 0.0 <= reuse_angle < 90.0):
            msg = f"reuse_angle must be a finite angle in [0, 90) degrees, got {reuse_angle}"
            raise ValueError(msg)
        if nodes is None:
            nodes = getattr(tracer, "nodes", None)
            if nodes is None:
                msg = "give the nodes of the tracer's values (nodes=...)"
                raise ValueError(msg)
        node_array = np.array(nodes, dtype=np.int64).reshape(-1)
        node_array.setflags(write=False)
        tabled = getattr(tracer, "tabled", None)
        if tabled is not None and not np.all(np.isin(tabled.nodes, node_array)):
            msg = "every tabled column of the tracer must belong to one of its nodes"
            raise ValueError(msg)
        self._tracer = tracer
        self._nodes = node_array
        self._tabled: TabledColumns | None = tabled
        self._width = node_array.size + (0 if tabled is None else len(tabled))
        self._reuse_angle = float(reuse_angle)
        self._tolerance = max(math.radians(reuse_angle), _SAME_DIRECTION_RAD)
        # cells as wide as the tolerance: a trace within it is in one of 27 neighbouring cells
        self._cell = self._tolerance
        self._cells: dict[tuple[int, int, int], list[int]] = {}
        self._state = b""  # of the tracer, when it traced the directions in _cells
        self._directions = np.zeros((0, 3))
        self._table = np.zeros((0, self._width))
        self._count = 0

    @property
    def nodes(self) -> NDArray[np.int64]:
        """Node numbers of the loads' columns."""
        return self._nodes

    @property
    def tabled(self) -> TabledColumns | None:
        """The tracer's tabled columns, or ``None``."""
        return self._tabled

    @property
    def reuse_angle(self) -> float:
        """Angle [deg] within which a traced direction is reused."""
        return self._reuse_angle

    @property
    def traces(self) -> int:
        """How many directions have been traced so far."""
        return self._count

    @property
    def directions(self) -> NDArray[np.float64]:
        """The traced directions, ``(traces, 3)``, in the order they were traced.

        A direction traced again for other coatings is there once for each.
        """
        out = self._directions[: self._count].copy()
        out.setflags(write=False)
        return out

    def _trace(self, direction: NDArray[np.float64]) -> int:
        result = np.asarray(self._tracer(direction), dtype=np.float64).reshape(-1)
        if result.size != self._width:
            tabled = "" if self._tabled is None else f" and {len(self._tabled)} tabled columns"
            msg = f"the tracer returned {result.size} values for {self._nodes.size} nodes{tabled}"
            raise ValueError(msg)
        if self._count == self._table.shape[0]:
            grow = max(16, self._count // 2)
            self._table = np.vstack([self._table, np.zeros((grow, self._width))])
            self._directions = np.vstack([self._directions, np.zeros((grow, 3))])
        self._table[self._count] = result
        self._directions[self._count] = direction
        self._count += 1
        return self._count - 1

    def _forget_other_states(self) -> None:
        """Stop reusing what was traced before the tracer's state changed.

        The rows stay: the schedules given before point to them.
        """
        read = getattr(self._tracer, "state", None)
        state = read() if callable(read) else b""
        if state != self._state:
            self._cells = {}
            self._state = state

    def _find(self, direction: tuple[float, float, float], key: tuple[int, int, int]) -> int | None:
        """The nearest traced direction within the tolerance, from the 27 neighbouring cells.

        A direction within the tolerance (an angle) is within it as a chord
        too, so at most one cell away along each axis.
        """
        best, best_angle = None, self._tolerance
        x, y, z = direction
        for dx, dy, dz in _NEIGHBOURS:
            for k in self._cells.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                tx, ty, tz = self._directions[k]
                chord = math.sqrt((tx - x) ** 2 + (ty - y) ** 2 + (tz - z) ** 2)
                angle = 2.0 * math.asin(min(1.0, 0.5 * chord))
                if angle <= best_angle:
                    best, best_angle = k, angle
        return best

    def schedule(self, timeline: Timeline) -> SunSchedule:
        """Assign a traced direction to every lit position, tracing the ones not yet known.

        Directions are taken in the order they first appear; the work grows
        linearly with the number of positions.
        """
        irradiance = np.asarray(timeline.sunlit_fraction * timeline.solar_constant)
        index = np.full(len(timeline), -1, dtype=np.int64)
        lit = np.flatnonzero(irradiance > 0.0)
        before = self._count
        self._forget_other_states()
        if lit.size:
            dirs = unit(timeline.sun_direction_body[lit])
            # positions with the same direction (to 1e-12) are looked up once
            _, first, inverse = np.unique(
                np.round(dirs, 12), axis=0, return_index=True, return_inverse=True
            )
            keys = np.floor(dirs[first] / self._cell).astype(np.int64).tolist()
            unique_dirs = dirs[first].tolist()
            chosen = np.empty(first.size, dtype=np.int64)
            for u in np.argsort(first, kind="stable").tolist():
                key = (keys[u][0], keys[u][1], keys[u][2])
                d = (unique_dirs[u][0], unique_dirs[u][1], unique_dirs[u][2])
                found = self._find(d, key)
                if found is None:
                    found = self._trace(dirs[first[u]])
                    self._cells.setdefault(key, []).append(found)
                chosen[u] = found
            index[lit] = chosen[inverse.reshape(-1)]
        index.setflags(write=False)
        irradiance.setflags(write=False)
        return SunSchedule(index=index, irradiance=irradiance, new_traces=self._count - before)

    def loads(self, timeline: Timeline, *, chunk: int = 4096) -> NodeLoads:
        """Absorbed sunlight [W] per position and node over the time line.

        The result is filled ``chunk`` positions at a time, so the memory used
        beyond the result and the traced table stays small.
        """
        if chunk < 1:
            msg = f"chunk must be at least 1, got {chunk}"
            raise ValueError(msg)
        plan = self.schedule(timeline)
        values = np.zeros((len(timeline), self._width))
        table = self._table[: self._count]
        for start in range(0, len(timeline), chunk):
            stop = min(len(timeline), start + chunk)
            idx = plan.index[start:stop]
            rows = np.flatnonzero(idx >= 0)
            if rows.size:
                block = table[idx[rows]]
                block *= plan.irradiance[start:stop][rows, None]
                values[start + rows] = block
        n = self._nodes.size
        tabled = (
            None
            if self._tabled is None
            else TabledShares(columns=self._tabled, values=values[:, n:])
        )
        return NodeLoads._own(timeline.time, self._nodes, values[:, :n], tabled)
