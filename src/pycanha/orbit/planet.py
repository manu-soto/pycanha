"""Planet infrared and albedo loads from direction maps.

At planet scale a spacecraft is a point: whether a ray leaving it reaches the
planet, and where, depends on the ray's direction only. A *direction map*
records, for every node and every bin of directions in the body frame, how
much power the node absorbs per unit radiosity of whatever is seen through
that bin -- shadows and reflections on the spacecraft included when a ray
tracer produced it. The map depends on the geometry and the optical
properties only, so one map serves every position, attitude and orbit; at
each position only the planet's radiosity per bin changes, and that is
computed here analytically from the planet sphere.

* :class:`DirectionGrid` -- direction bins, each represented by weighted
  sample directions.
* :class:`DirectionMaps` -- the per-band ``nodes x bins`` matrices [m^2].
* :class:`MapProvider` -- anything that produces maps.
  :class:`AnalyticMapProvider` computes them in closed form for unshadowed
  plates and spheres; :class:`SceneMapProvider` traces them on a radiative
  scene, one exchange trace per band with the engine's escape-direction
  tally, and :meth:`DirectionMaps.from_tallies` reads the tally of a trace
  made for another purpose.
* :func:`planet_loads` -- the infrared and albedo loads over a time line, with
  the planet's albedo and temperature taken from the mission's
  :class:`~pycanha.orbit.Planet`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from scipy.sparse import csr_matrix, vstack

from ._fold import GridSamples, engine_fold, fold, sparse_shape
from ._geometry import unit
from .bodies import SurfaceMap
from .eclipse import cap_overlap_rad
from .loads import NodeLoads, TabledColumns, TabledShares, _face_groups

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import ArrayLike, NDArray

    from ..radiative import AccumConfig, RadiativeScene, TraceSettings
    from .timeline import Timeline

__all__ = [
    "AnalyticMapProvider",
    "DirectionGrid",
    "DirectionMaps",
    "MapProvider",
    "PlanetLoads",
    "Plate",
    "SceneMapProvider",
    "Sphere",
    "TabledMap",
    "planet_loads",
]

#: The two bands of a direction map: planet infrared emission and reflected sunlight.
_BANDS = ("infrared", "solar")
#: The radiative engine's name of each band.
_ENGINE_BANDS = {"infrared": "IR", "solar": "Solar"}

_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
_INVERSE_GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0
#: The finest octahedral grid, as the radiative engine's tally allows.
_OCTAHEDRAL_MAX_RESOLUTION = 4096


def _check_band(band: str) -> None:
    if band not in _BANDS:
        msg = f"band is one of {_BANDS}, got {band!r}"
        raise ValueError(msg)


def _octahedral_square(
    directions: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The point (u, v) of the square [-1, 1]^2 each direction folds to (equal-area octahedral map).

    In each octant the distance ``|u| + |v|`` from the centre is ``sqrt(1 - |z|)``
    (2 minus it below the equator) and the share of it along ``v`` is the azimuth
    ``atan2(|y|, |x|)`` over pi / 2; a negative zero counts as positive.
    """
    d = unit(directions)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    radius = np.sqrt(np.clip(1.0 - np.abs(z), 0.0, None))
    along_v = radius * np.arctan2(np.abs(y), np.abs(x)) / (math.pi / 2.0)
    along_u = radius - along_v
    lower = z < 0.0
    u = np.where(lower, 1.0 - along_v, along_u)
    v = np.where(lower, 1.0 - along_u, along_v)
    return np.where(x < 0.0, -u, u), np.where(y < 0.0, -v, v)


def _octahedral_direction(u: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
    """The unit directions of points of the square: the inverse of :func:`_octahedral_square`."""
    abs_u, abs_v = np.abs(u), np.abs(v)
    signed = 1.0 - (abs_u + abs_v)  # positive inside the diamond (upper hemisphere)
    radius = 1.0 - np.abs(signed)
    safe = np.where(radius > 0.0, radius, 1.0)
    azimuth = np.where(radius > 0.0, ((abs_v - abs_u) / safe + 1.0) * (math.pi / 4.0), 0.0)
    sine = radius * np.sqrt(np.clip(2.0 - radius * radius, 0.0, None))
    return np.stack(
        [
            np.copysign(np.cos(azimuth), u) * sine,
            np.copysign(np.sin(azimuth), v) * sine,
            np.copysign(1.0 - radius * radius, signed),
        ],
        axis=-1,
    )


@dataclass(frozen=True, eq=False, kw_only=True)
class DirectionGrid:
    """Bins of directions on the unit sphere, in the body frame.

    Each bin is represented by sample directions with solid-angle weights
    [sr] that add up to the bin's solid angle. ``binning`` (when known) maps
    any directions to their bin numbers, as a ray tracer that tallies escaping
    rays would bin them.
    """

    directions: NDArray[np.float64]
    weights: NDArray[np.float64]
    bins: NDArray[np.int64]
    n_bins: int
    binning: Callable[[NDArray[np.float64]], NDArray[np.int64]] | None = None
    #: Solid angle of each bin [sr], the sum of its samples' weights.
    solid_angle: NDArray[np.float64] = field(init=False)
    #: Angular radius [rad] of a cap with each sample's solid angle.
    sample_radius_rad: NDArray[np.float64] = field(init=False)
    _cos_radius: NDArray[np.float64] = field(init=False, repr=False)
    _sin_radius: NDArray[np.float64] = field(init=False, repr=False)
    _share: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        d = np.array(self.directions, dtype=np.float64)
        w = np.array(self.weights, dtype=np.float64)
        b = np.array(self.bins, dtype=np.int64)
        if not (d.ndim == 2 and d.shape == (w.size, 3) and b.size == w.size):
            msg = "a direction grid needs (S, 3) directions with S weights and S bin numbers"
            raise ValueError(msg)
        if b.size and (b.min() < 0 or b.max() >= self.n_bins):
            msg = "sample bin numbers must lie in [0, n_bins)"
            raise ValueError(msg)
        if np.any(np.diff(b) < 0):
            # samples are kept grouped by bin; their order carries no meaning
            order = np.argsort(b, kind="stable")
            d, w, b = d[order], w[order], b[order]
        omega = np.bincount(b, w, minlength=self.n_bins)
        radius = 2.0 * np.arcsin(np.sqrt(np.clip(w / (4.0 * math.pi), 0.0, 1.0)))
        # per sample, kept for every position: the cap's cosine and sine, the share of its bin
        share = np.divide(w, omega[b], out=np.zeros_like(w), where=omega[b] > 0.0)
        for name, value in (
            ("directions", d),
            ("weights", w),
            ("bins", b),
            ("solid_angle", omega),
            ("sample_radius_rad", radius),
            ("_cos_radius", np.cos(radius)),
            ("_sin_radius", np.sin(radius)),
            ("_share", share),
        ):
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @classmethod
    def lat_long(cls, *, n_longitude: int, n_latitude: int, samples: int = 2) -> DirectionGrid:
        """Bins of equal longitude and latitude steps about the body Z axis.

        Longitude is measured from +X towards +Y in ``[-180, 180)``, latitude
        from the XY plane towards +Z. Each bin holds ``samples ** 2``
        directions of equal weight, spread over it as a rank-1 lattice in
        (longitude, sine of latitude): no two samples of a bin share a
        latitude or a longitude.
        """
        if n_longitude < 1 or n_latitude < 1 or samples < 1:
            msg = "lat_long needs at least one bin in each direction and one sample"
            raise ValueError(msg)
        per_bin = samples * samples
        d_lon = 2.0 * math.pi / n_longitude
        z_edges = np.sin(np.linspace(-math.pi / 2.0, math.pi / 2.0, n_latitude + 1))
        dz = np.diff(z_edges)
        k = np.arange(per_bin)
        u = (k + 0.5) / per_bin  # fraction of the bin in sine of latitude
        v = (0.5 + k * _INVERSE_GOLDEN_RATIO) % 1.0  # fraction of the bin in longitude
        # every (lat bin, lon bin, sample)
        zz = z_edges[:-1, None, None] + dz[:, None, None] * u[None, None, :]
        ll = -math.pi + d_lon * (np.arange(n_longitude)[None, :, None] + v[None, None, :])
        zz, ll = np.broadcast_arrays(zz, ll)
        rho = np.sqrt(np.clip(1.0 - zz * zz, 0.0, None))
        directions = np.stack([rho * np.cos(ll), rho * np.sin(ll), zz], axis=-1).reshape(-1, 3)
        weight = (dz[:, None] * d_lon / per_bin) * np.ones((1, n_longitude))
        weights = np.repeat(weight.reshape(-1), per_bin)
        bins = np.repeat(np.arange(n_latitude * n_longitude, dtype=np.int64), per_bin)

        def binning(d: NDArray[np.float64]) -> NDArray[np.int64]:
            v = unit(d)
            i_lon = np.floor((np.arctan2(v[..., 1], v[..., 0]) + math.pi) / d_lon).astype(np.int64)
            i_lat = np.searchsorted(z_edges, v[..., 2], side="right") - 1
            i_lon = np.clip(i_lon, 0, n_longitude - 1)
            i_lat = np.clip(i_lat, 0, n_latitude - 1)
            return np.asarray(i_lat * n_longitude + i_lon, dtype=np.int64)

        return cls(
            directions=directions,
            weights=weights,
            bins=bins,
            n_bins=n_latitude * n_longitude,
            binning=binning,
        )

    @classmethod
    def from_binning(
        cls,
        binning: Callable[[NDArray[np.float64]], NDArray[np.int64]],
        *,
        n_bins: int,
        samples: int | None = None,
    ) -> DirectionGrid:
        """A grid for any binning scheme, sampled by a Fibonacci lattice of equal weights.

        Use it to evaluate a map whose bins were defined elsewhere (by a ray
        tracer's tally, for instance): ``binning`` maps ``(S, 3)`` unit
        directions to bin numbers in ``[0, n_bins)``. ``samples`` defaults to
        four per bin. Bins that no sample falls in get zero solid angle and
        stay empty.
        """
        count = 4 * n_bins if samples is None else samples
        k = np.arange(count, dtype=np.float64)
        z = 1.0 - (2.0 * k + 1.0) / count
        rho = np.sqrt(1.0 - z * z)
        phi = _GOLDEN_ANGLE * k
        directions = np.column_stack([rho * np.cos(phi), rho * np.sin(phi), z])
        weights = np.full(count, 4.0 * math.pi / count)
        bins = np.asarray(binning(directions), dtype=np.int64)
        return cls(
            directions=directions, weights=weights, bins=bins, n_bins=n_bins, binning=binning
        )

    @classmethod
    def octahedral(cls, resolution: int, *, samples: int = 2) -> DirectionGrid:
        """The grid of the radiative engine's escape-direction tally: equal-area octahedral cells.

        The sphere is folded onto the square ``[-1, 1]^2``, the upper
        hemisphere (``z >= 0``) into the diamond ``|u| + |v| <= 1`` and the
        lower one into the four corners outside it. The fold keeps areas, so
        the ``resolution x resolution`` square cells all hold
        ``4 pi / resolution^2`` sr, and a uniform ``samples x samples``
        sub-grid of a cell's square gives samples of equal weight spread
        evenly over the cell. Cells are numbered row by row,
        ``j * resolution + i`` with ``i`` the column along ``u`` and ``j`` the
        row along ``v``: the numbering of
        :class:`pycanha.radiative.DirectionGrid`, so a tally's columns are
        this grid's bins.
        """
        if not 1 <= resolution <= _OCTAHEDRAL_MAX_RESOLUTION or samples < 1:
            msg = (
                f"an octahedral grid needs 1 <= resolution <= {_OCTAHEDRAL_MAX_RESOLUTION} "
                f"and at least one sample, got {resolution} and {samples}"
            )
            raise ValueError(msg)
        n, s = int(resolution), int(samples)
        step = 2.0 / n
        offset = (np.arange(s) + 0.5) / s
        # every (row j, column i, sub-row, sub-column), so samples come grouped by bin in bin order
        u = -1.0 + step * (np.arange(n)[None, :, None, None] + offset[None, None, None, :])
        v = -1.0 + step * (np.arange(n)[:, None, None, None] + offset[None, None, :, None])
        u, v = np.broadcast_arrays(u, v)
        directions = _octahedral_direction(u, v).reshape(-1, 3)
        count = n * n * s * s
        weights = np.full(count, 4.0 * math.pi / count)
        bins = np.repeat(np.arange(n * n, dtype=np.int64), s * s)

        def binning(d: NDArray[np.float64]) -> NDArray[np.int64]:
            su, sv = _octahedral_square(np.asarray(d, dtype=np.float64))
            column = np.clip(np.floor((su + 1.0) * 0.5 * n), 0, n - 1).astype(np.int64)
            row = np.clip(np.floor((sv + 1.0) * 0.5 * n), 0, n - 1).astype(np.int64)
            return np.asarray(row * n + column, dtype=np.int64)

        return cls(directions=directions, weights=weights, bins=bins, n_bins=n * n, binning=binning)


@dataclass(frozen=True, eq=False, kw_only=True)
class TabledMap:
    """The part of a band's map taken by faces whose absorptance is a table.

    Row ``k`` of ``matrix`` (columns, bins) [m^2] is the map of the faces of
    column ``k`` of ``columns``: for the infrared band their emissivity is the
    table, for the solar band (albedo) their solar absorptivity. It is already
    part of the node's row of the band's map.
    """

    columns: TabledColumns
    matrix: csr_matrix


@dataclass(frozen=True, eq=False, kw_only=True)
class DirectionMaps:
    """Direction maps of some nodes on a grid, one sparse matrix per band.

    ``infrared[k, b]`` and ``solar[k, b]`` [m^2] are the power node
    ``nodes[k]`` absorbs per unit radiosity [W/m^2] of a diffuse surface that
    fills bin ``b`` as seen from the spacecraft. A band the maps were not made
    for is ``None``. ``infrared_tabled`` and ``solar_tabled`` (optional) hold
    the part of each band taken by faces with a tabled absorptance.
    """

    grid: DirectionGrid
    nodes: NDArray[np.int64]
    infrared: csr_matrix | None = None
    solar: csr_matrix | None = None
    infrared_tabled: TabledMap | None = None
    solar_tabled: TabledMap | None = None

    def __post_init__(self) -> None:
        nodes = np.array(self.nodes, dtype=np.int64).reshape(-1)
        nodes.setflags(write=False)
        object.__setattr__(self, "nodes", nodes)
        expected = (nodes.size, self.grid.n_bins)
        for name in _BANDS:
            m = getattr(self, name)
            if m is not None and m.shape != expected:
                msg = f"{name} map is {m.shape}, expected (nodes, bins) = {expected}"
                raise ValueError(msg)
            tabled: TabledMap | None = getattr(self, f"{name}_tabled")
            if tabled is None:
                continue
            if m is None:
                msg = f"a tabled {name} map needs the {name} map"
                raise ValueError(msg)
            if tabled.matrix.shape != (len(tabled.columns), self.grid.n_bins):
                msg = (
                    f"tabled {name} map is {tabled.matrix.shape}, expected "
                    f"(columns, bins) = ({len(tabled.columns)}, {self.grid.n_bins})"
                )
                raise ValueError(msg)
            if not np.all(np.isin(tabled.columns.nodes, nodes)):
                msg = f"every tabled {name} column must belong to a node of the maps"
                raise ValueError(msg)

    def band(self, name: str) -> csr_matrix:
        """The map of one band, ``"infrared"`` or ``"solar"``."""
        _check_band(name)
        m: csr_matrix | None = getattr(self, name)
        if m is None:
            msg = f"these maps have no {name} band"
            raise ValueError(msg)
        return m

    def tabled(self, name: str) -> TabledMap | None:
        """The tabled part of one band, ``"infrared"`` or ``"solar"``, or ``None``."""
        _check_band(name)
        found: TabledMap | None = getattr(self, f"{name}_tabled")
        return found

    @classmethod
    def from_tallies(
        cls,
        *,
        infrared: object = None,
        solar: object = None,
        face_nodes: ArrayLike | None = None,
        samples: int = 2,
        materials: object = None,
    ) -> DirectionMaps:
        """Maps from the escape-direction tallies of exchange traces.

        ``infrared`` and ``solar`` are results of the radiative engine's
        exchange accumulators (``ExchangeResult`` or ``NodeExchangeResult``)
        traced in that band with an escape tally (an ``EscapeTallyConfig``):
        the infrared trace that gives the radiative couplings serves as it
        is. Entry (row, cell) of a tally is the row's absorbing area times the
        share of its emission that left the scene through the cell [m^2]; by
        reciprocity that is the power the row absorbs per unit radiosity of a
        diffuse surface filling the cell, which is what a map holds. Node rows
        are used as they are; face rows are summed by ``face_nodes`` (one node
        number per scene face, negative for a face in no node). The grid is
        :meth:`DirectionGrid.octahedral` at the tally's resolution with
        ``samples x samples`` samples per cell, in the frame the scene was
        traced in -- the body frame of the orbit's attitude.

        ``materials`` is the material table of the traced scene
        (``scene.materials()``). Faces whose emissivity (infrared) or solar
        absorptivity (solar) is a table are also summed per node, table and
        traced value into the band's :class:`TabledMap`, so the loads can
        follow their temperature; that needs a tally in face rows, and a
        node-row tally of such a band is refused.
        """
        tallies: dict[str, tuple[NDArray[np.int64], csr_matrix]] = {}
        tabled: dict[str, TabledMap] = {}
        for band, result in (("infrared", infrared), ("solar", solar)):
            if result is not None:
                rows, matrix, by_face = _tally_rows(band, result, face_nodes)
                tallies[band] = (rows, matrix)
                found = _tabled_tally(band, materials, face_nodes, by_face)
                if found is not None:
                    tabled[band] = found
        if not tallies:
            msg = "give the infrared result, the solar result or both"
            raise ValueError(msg)
        cells = {sparse_shape(matrix)[1] for _, matrix in tallies.values()}
        if len(cells) != 1:
            msg = f"the bands' tallies are on different grids ({sorted(cells)} cells)"
            raise ValueError(msg)
        n_cells = cells.pop()
        resolution = math.isqrt(n_cells)
        if resolution * resolution != n_cells:
            msg = f"a tally has resolution^2 cells, got {n_cells}"
            raise ValueError(msg)
        nodes = np.unique(np.concatenate([rows for rows, _ in tallies.values()]))
        maps: dict[str, csr_matrix] = {}
        for band, (rows, matrix) in tallies.items():
            if np.array_equal(rows, nodes):
                maps[band] = csr_matrix(matrix)
            else:
                # a band whose rows are a subset (or another order) of the nodes
                place = csr_matrix(
                    (np.ones(rows.size), (np.searchsorted(nodes, rows), np.arange(rows.size))),
                    shape=(nodes.size, rows.size),
                )
                maps[band] = csr_matrix(place @ matrix)
        return cls(
            grid=DirectionGrid.octahedral(resolution, samples=samples),
            nodes=nodes,
            infrared=maps.get("infrared"),
            solar=maps.get("solar"),
            infrared_tabled=tabled.get("infrared"),
            solar_tabled=tabled.get("solar"),
        )


def _tabled_tally(
    band: str, materials: object, face_nodes: ArrayLike | None, by_face: csr_matrix | None
) -> TabledMap | None:
    """The tally rows of a band's tabled faces, summed per (node, table, traced value)."""
    if materials is None:
        return None
    faces = np.asarray(face_nodes if face_nodes is not None else [], dtype=np.int64).reshape(-1)
    groups = _face_groups(materials, faces, band)
    if groups.columns is None:
        return None
    if by_face is None:
        msg = (
            f"the scene's {band} absorptances are tables: their faces need a tally in face rows "
            "(trace with face rows, node_rows=False), a node-row tally mixes them with the others"
        )
        raise ValueError(msg)
    summed = csr_matrix(
        (np.ones(groups.faces.size), (groups.column, groups.faces)),
        shape=(len(groups.columns), sparse_shape(by_face)[0]),
    )
    return TabledMap(columns=groups.columns, matrix=csr_matrix(summed @ by_face))


def _tally_rows(
    band: str, result: object, face_nodes: ArrayLike | None
) -> tuple[NDArray[np.int64], csr_matrix, csr_matrix | None]:
    """The node numbers and the node-row tally of one exchange result, and its face rows if any."""
    escape = getattr(result, "escape", None)
    if escape is None:
        msg = f"the {band} result holds no escape tally: trace it with an EscapeTallyConfig"
        raise ValueError(msg)
    traced = getattr(getattr(result, "band", None), "name", None)
    if traced is not None and traced != _ENGINE_BANDS[band]:
        msg = f"the {band} map needs a trace in band {_ENGINE_BANDS[band]}, got {traced}"
        raise ValueError(msg)
    matrix = csr_matrix(escape, dtype=np.float64)
    result_nodes = getattr(result, "nodes", None)
    if result_nodes is not None:
        rows = np.asarray(result_nodes, dtype=np.int64).reshape(-1)
        if rows.size != sparse_shape(matrix)[0] or np.unique(rows).size != rows.size:
            msg = f"the {band} result's nodes do not label its {sparse_shape(matrix)[0]} tally rows"
            raise ValueError(msg)
        return rows, matrix, None
    if face_nodes is None:
        msg = "a tally in face rows needs face_nodes (one node number per scene face)"
        raise ValueError(msg)
    faces = np.asarray(face_nodes, dtype=np.int64).reshape(-1)
    if faces.size != sparse_shape(matrix)[0]:
        msg = f"face_nodes has {faces.size} entries for {sparse_shape(matrix)[0]} tally rows"
        raise ValueError(msg)
    keep = np.flatnonzero(faces >= 0)
    rows, column = np.unique(faces[keep], return_inverse=True)
    summed = csr_matrix(
        (np.ones(keep.size), (column.reshape(-1), keep)), shape=(rows.size, faces.size)
    )
    return rows, csr_matrix(summed @ matrix), matrix


class MapProvider(Protocol):
    """Produces the direction maps of a spacecraft for the bands asked for.

    :class:`AnalyticMapProvider` computes them in closed form;
    :class:`SceneMapProvider` returns the per-node escape-direction tallies of
    exchange traces in the same form, on the :meth:`DirectionGrid.octahedral`
    grid its tally bins into. Another provider may use any grid
    (:meth:`DirectionGrid.from_binning` builds one for any binning).
    """

    def direction_maps(self, bands: Sequence[str] = _BANDS) -> DirectionMaps:
        """The maps of the given bands (``"infrared"``, ``"solar"``)."""
        ...


@dataclass(frozen=True, kw_only=True)
class Plate:
    """A flat element of area ``area`` [m^2] facing ``normal`` (body frame).

    Absorptances are per band: infrared (for planet emission) and solar (for
    albedo). A two-sided plate absorbs on both faces. ``infrared_table`` and
    ``solar_table`` name tables of the thermal model's parameters that give
    the absorptance against the node's temperature; the numbers are the
    absorptances of the maps.
    """

    node: int
    normal: tuple[float, float, float]
    area: float
    absorptance_infrared: float = 1.0
    absorptance_solar: float = 1.0
    two_sided: bool = False
    infrared_table: str = ""
    solar_table: str = ""

    def response(self, directions: NDArray[np.float64], band: str) -> NDArray[np.float64]:
        """Power absorbed per unit radiance and solid angle from each direction [m^2]."""
        _check_band(band)
        n = unit(np.asarray(self.normal, dtype=np.float64))
        c = directions @ n
        cos = np.abs(c) if self.two_sided else np.clip(c, 0.0, None)
        alpha = self.absorptance_infrared if band == "infrared" else self.absorptance_solar
        return np.asarray(alpha * self.area * cos, dtype=np.float64)


@dataclass(frozen=True, kw_only=True)
class Sphere:
    """A sphere of radius ``radius`` [m]: the same cross-section from every direction.

    ``infrared_table`` and ``solar_table`` as for :class:`Plate`.
    """

    node: int
    radius: float
    absorptance_infrared: float = 1.0
    absorptance_solar: float = 1.0
    infrared_table: str = ""
    solar_table: str = ""

    def response(self, directions: NDArray[np.float64], band: str) -> NDArray[np.float64]:
        """Power absorbed per unit radiance and solid angle from each direction [m^2]."""
        _check_band(band)
        alpha = self.absorptance_infrared if band == "infrared" else self.absorptance_solar
        return np.full(directions.shape[0], alpha * math.pi * self.radius**2)


@dataclass(frozen=True, eq=False, kw_only=True)
class AnalyticMapProvider:
    """Direction maps in closed form for elements that neither shade nor see each other.

    For an element of response ``g(d)`` [m^2] the map of bin ``b`` is
    ``(1 / pi) * integral over b of g(d) d omega``, evaluated on the grid's
    samples: a diffuse surface of radiosity ``J`` has radiance ``J / pi``.
    Elements of the same node add up; elements with a table for a band also
    add up per node, table and absorptance into that band's tabled map.
    """

    grid: DirectionGrid
    elements: Sequence[Plate | Sphere]

    def direction_maps(self, bands: Sequence[str] = _BANDS) -> DirectionMaps:
        """The maps of the given bands (``"infrared"``, ``"solar"``)."""
        nodes = np.unique(np.array([e.node for e in self.elements], dtype=np.int64))
        row = np.searchsorted(nodes, [e.node for e in self.elements])
        out: dict[str, csr_matrix] = {}
        tabled: dict[str, TabledMap] = {}
        g = self.grid
        for band in bands:
            _check_band(band)
            dense = np.zeros((nodes.size, g.n_bins))
            groups: dict[tuple[int, str, float], NDArray[np.float64]] = {}
            for k, element in zip(row, self.elements, strict=True):
                per_sample = g.weights * element.response(g.directions, band) / math.pi
                binned = np.bincount(g.bins, per_sample, minlength=g.n_bins)
                dense[k] += binned
                table = element.infrared_table if band == "infrared" else element.solar_table
                if table:
                    alpha = (
                        element.absorptance_infrared
                        if band == "infrared"
                        else element.absorptance_solar
                    )
                    key = (int(element.node), table, float(alpha))
                    groups[key] = groups.get(key, np.zeros(g.n_bins)) + binned
            out[band] = csr_matrix(dense)
            if groups:
                columns = TabledColumns(
                    nodes=np.array([k[0] for k in groups], dtype=np.int64),
                    tables=tuple(k[1] for k in groups),
                    reference=np.array([k[2] for k in groups], dtype=np.float64),
                )
                tabled[band] = TabledMap(
                    columns=columns, matrix=csr_matrix(np.array(list(groups.values())))
                )
        return DirectionMaps(
            grid=g,
            nodes=nodes,
            infrared=out.get("infrared"),
            solar=out.get("solar"),
            infrared_tabled=tabled.get("infrared"),
            solar_tabled=tabled.get("solar"),
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class SceneMapProvider:
    """Direction maps traced on a radiative scene that holds the spacecraft, in its body frame.

    One exchange trace per band with the engine's escape-direction tally
    (``EscapeTallyConfig``): every path that leaves the spacecraft, directly
    or after reflections and transmissions on it, is binned by the direction
    it leaves in. By reciprocity that is what the node absorbs from a distant
    diffuse source seen in that direction, so the spacecraft's own shadows and
    reflections are in the maps, and one trace per band serves every position,
    attitude and orbit. The scene must not hold the planet (a part of kind
    ``CelestialBody`` would absorb what the planet is to send), and its frame
    is the body frame of the attitude laws.

    ``face_nodes`` gives the node number of each scene face (for a thermal
    model, ``model.gmm.mesh.node_numbers``), negative to leave a face out; a
    node of a submodel goes by its key (:func:`pycanha.tmm.keys.key`).
    The tally's grid has ``resolution x resolution`` cells
    (:meth:`DirectionGrid.octahedral`, ``samples x samples`` samples per cell
    for the fold). ``config`` is the accumulator configuration (the engine's
    default when ``None``; the Tiled layout for a large model). The tally is
    kept in node rows when the engine has a node accumulator (``node_rows``
    ``None`` or ``True``), in face rows summed afterwards otherwise; its memory
    is rows x resolution^2 x 8 bytes on the GPU and as much on the host. A
    band whose faces have a tabled absorptance (the scene's
    ``materials()``: emissivity for infrared, solar absorptivity for solar)
    is traced in face rows and its tabled faces are kept per node and table
    (:class:`TabledMap`), so its loads follow their temperature;
    ``node_rows=True`` is then refused.
    ``settings.normal_emission`` is refused: the reciprocity needs diffuse
    emission.

    Accuracy. A tally takes the escapes through a cell as spread evenly over
    it, and :func:`planet_loads` gives each cell the planet's mean radiosity
    over the whole cell (its covered share at the limb). The error left is
    second order in the cell size while the planet's disc spans many cells:
    resolution 64 (cells of about 3.2 degrees) keeps it within about 1e-3 in
    a low orbit and 128 within a few parts in 10^4, except on faces that see a
    sliver of the planet over their horizon or a small disc far away, which
    need 256 to 512. The Monte Carlo noise is that of the one trace, the same
    at every position, so an orbit mean does not average it down: for a black
    face whose planet view factor is ``F`` it is about
    ``sqrt((1 - F) / (F * rays_per_face))`` of the load -- 1e-3 on a face
    looking at the planet from a low orbit at 200 000 rays, several per cent
    on a face that sees only a sliver of it.
    """

    scene: RadiativeScene
    settings: TraceSettings
    face_nodes: NDArray[np.integer[Any]]
    resolution: int = 128
    samples: int = 2
    config: AccumConfig | None = None
    node_rows: bool | None = None

    def __post_init__(self) -> None:
        faces = np.array(self.face_nodes, dtype=np.int64).reshape(-1)
        # the engine's node accumulator takes 32-bit node numbers, -1 for no node
        faces = np.where(faces < 0, -1, faces).astype(np.int32)
        faces.setflags(write=False)
        object.__setattr__(self, "face_nodes", faces)
        if not 1 <= self.resolution <= _OCTAHEDRAL_MAX_RESOLUTION or self.samples < 1:
            msg = (
                f"resolution must be 1 to {_OCTAHEDRAL_MAX_RESOLUTION} and samples at least 1, "
                f"got {self.resolution} and {self.samples}"
            )
            raise ValueError(msg)
        if getattr(self.settings, "normal_emission", False):
            msg = "the maps need diffuse emission: trace them without normal_emission"
            raise ValueError(msg)

    def direction_maps(self, bands: Sequence[str] = _BANDS) -> DirectionMaps:
        """The maps of the given bands (``"infrared"``, ``"solar"``), one trace each."""
        from pycanha import radiative  # noqa: PLC0415 - the GPU engine is loaded on first use

        # untyped on purpose: the tally is newer than some engines' type stubs
        engine: Any = radiative
        for band in bands:
            _check_band(band)
        if not hasattr(engine, "EscapeTallyConfig"):
            msg = "this pycanha-core has no escape-direction tally (EscapeTallyConfig)"
            raise RuntimeError(msg)
        node_rows = self.node_rows
        if node_rows is None:
            node_rows = hasattr(engine, "NodeExchangeAccumulator")
        read = getattr(self.scene, "materials", None)
        materials = None if read is None else read()
        faces = np.asarray(self.face_nodes, dtype=np.int64)
        tabled = {b for b in bands if _face_groups(materials, faces, b).columns is not None}
        if tabled and self.node_rows:
            msg = (
                f"the scene's {sorted(tabled)} absorptances are tables: their maps need face "
                "rows, leave node_rows None or False"
            )
            raise ValueError(msg)
        config = self.config if self.config is not None else engine.AccumConfig()
        escape = engine.EscapeTallyConfig(self.resolution)
        results: dict[str, object] = {}
        for band in bands:
            engine_band = getattr(engine.Band, _ENGINE_BANDS[band])
            # a band with tabled faces keeps face rows, grouped per table afterwards
            if node_rows and band not in tabled:
                accumulator = engine.NodeExchangeAccumulator(
                    self.scene, engine_band, self.face_nodes, config, escape=escape
                )
            else:
                accumulator = engine.ExchangeAccumulator(self.scene, engine_band, config, escape)
            self.scene.accumulate_exchange(accumulator, self.settings)
            results[band] = accumulator.result()
        return DirectionMaps.from_tallies(
            infrared=results.get("infrared"),
            solar=results.get("solar"),
            face_nodes=self.face_nodes,
            samples=self.samples,
            materials=materials,
        )


@dataclass(frozen=True, eq=False, kw_only=True)
class PlanetLoads:
    """Planet infrared and albedo loads over a time line; ``None`` for a band not computed.

    A band is not computed when the maps lack it or the planet gives none
    (zero temperature, or zero albedo).
    """

    infrared: NodeLoads | None
    albedo: NodeLoads | None


@dataclass(frozen=True, eq=False)
class _View:
    """The samples that see the planet from one body-frame geometry."""

    seen: NDArray[np.int64]
    normal_body: NDArray[np.float64]
    aggregate: csr_matrix  # bins x seen: weight * cover / bin solid angle


def _planet_view(grid: DirectionGrid, centre: NDArray[np.float64], planet_radius: float) -> _View:
    """The samples that see the planet, how much of each is covered, and the points seen.

    Each sample stands for a small cap of its own solid angle; a sample that
    straddles the limb is covered by the exact fraction of that cap inside
    the planet's disc, so a limb running along a row of samples is not
    rounded to whole samples. The point seen is where the sample's direction
    meets the sphere, or the limb point nearest to it when it passes by.
    """
    dist = float(np.linalg.norm(centre))
    axis = centre / dist
    alpha = math.asin(min(1.0, planet_radius / dist))
    cos_a, sin_a = math.cos(alpha), math.sin(alpha)
    cos_all = grid.directions @ axis
    widest = float(grid.sample_radius_rad.max())
    candidate = np.flatnonzero(cos_all > math.cos(min(math.pi, alpha + widest)))
    cg = cos_all[candidate]
    cos_r, sin_r = grid._cos_radius[candidate], grid._sin_radius[candidate]
    # whole cell inside when gamma <= alpha - rho, outside when gamma >= alpha + rho
    inner = cg >= np.where(sin_r <= sin_a, cos_a * cos_r + sin_a * sin_r, 2.0)
    outer = cg <= cos_a * cos_r - sin_a * sin_r
    cover = inner.astype(np.float64)
    edge = np.flatnonzero(~inner & ~outer)
    if edge.size:
        rho = grid.sample_radius_rad[candidate[edge]]
        gamma = np.arccos(np.clip(cg[edge], -1.0, 1.0))
        cell = 4.0 * math.pi * np.sin(rho / 2.0) ** 2
        cover[edge] = cap_overlap_rad(alpha, rho, gamma) / cell
    keep = cover > 0.0
    seen = candidate[keep]
    b = cg[keep] * dist
    disc = b * b - (dist * dist - planet_radius * planet_radius)
    directions = grid.directions[seen]
    # points on the sphere; a sample that passes by the limb sees the limb point nearest to it
    normal = (
        (b - np.sqrt(np.clip(disc, 0.0, None)))[:, None] * directions - centre
    ) / planet_radius
    off = np.flatnonzero(disc < 0.0)
    if off.size:
        limb = b[off, None] * directions[off] - centre
        normal[off] = limb / np.linalg.norm(limb, axis=1, keepdims=True)
    bins = grid.bins[seen]
    weight = grid._share[seen] * cover[keep]
    # samples are grouped by bin and ``seen`` is increasing, so the rows are built in order
    indptr = np.zeros(grid.n_bins + 1, dtype=np.int64)
    np.cumsum(np.bincount(bins, minlength=grid.n_bins), out=indptr[1:])
    aggregate = csr_matrix((weight, np.arange(seen.size), indptr), shape=(grid.n_bins, seen.size))
    return _View(seen=seen, normal_body=normal, aggregate=aggregate)


class _MapReader:
    """Reads the planet's surface maps at the points seen, position by position.

    When both bands are computed from two maps on the same frame, the
    infrared read keeps the latitude and longitude of the points for the
    albedo read of the same chunk; :meth:`clear` drops them after each chunk.
    """

    def __init__(self, timeline: Timeline, *, both_bands: bool) -> None:
        planet = timeline.planet
        self._attitude = timeline.attitude
        self._frames: dict[str, NDArray[np.float64]] = {}
        for band, prop in (("infrared", planet.ir_temperature), ("solar", planet.albedo)):
            if isinstance(prop, SurfaceMap):
                self._frames[band] = prop.frame(timeline.sun_position)
        t, a = planet.ir_temperature, planet.albedo
        self._shared = (
            both_bands
            and isinstance(t, SurfaceMap)
            and isinstance(a, SurfaceMap)
            and (t.latitude_offset, t.longitude_offset) == (a.latitude_offset, a.longitude_offset)
        )
        self._located: dict[int, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}

    def clear(self) -> None:
        """Forget the points located for the chunk just done."""
        self._located.clear()

    def __call__(
        self, prop: SurfaceMap, view: _View, part: NDArray[np.intp], band: str, power: int
    ) -> NDArray[np.float64]:
        """The map's values at the points seen, one column per position of ``part``."""
        frame = self._frames[band]
        out = np.empty((view.seen.size, part.size))
        for col, k in enumerate(part):
            where = self._located.pop(int(k), None)
            if where is None:
                # body frame -> inertial -> matrix frame, as one 3 x 3 product
                p = view.normal_body @ (self._attitude[k].T @ frame[k])
                lat = np.degrees(np.arcsin(np.clip(p[:, 2], -1.0, 1.0)))
                where = (lat, np.degrees(np.arctan2(p[:, 1], p[:, 0])))
                if self._shared and band == "infrared":
                    self._located[int(k)] = where
            out[:, col] = prop.read(*where, power=power)
        return out


def _is_zero(prop: float | SurfaceMap) -> bool:
    if isinstance(prop, SurfaceMap):
        return not np.any(prop.values)
    return float(prop) == 0.0


def _stacked(maps: DirectionMaps, band: str) -> csr_matrix:
    """A band's map, with the rows of its tabled map below it."""
    tabled = maps.tabled(band)
    if tabled is None:
        return maps.band(band)
    return csr_matrix(vstack([maps.band(band), tabled.matrix], format="csr"))


def _split(timeline: Timeline, maps: DirectionMaps, band: str, q: NDArray[np.float64]) -> NodeLoads:
    """Loads of the nodes, with the tabled columns computed below them split off."""
    tabled = maps.tabled(band)
    n = maps.nodes.size
    shares = None if tabled is None else TabledShares(columns=tabled.columns, values=q[:, n:])
    return NodeLoads._own(timeline.time, maps.nodes, q[:, :n], shares)


def planet_loads(timeline: Timeline, maps: DirectionMaps, *, chunk: int = 64) -> PlanetLoads:
    """Planet infrared and albedo absorbed by each node of ``maps`` at every position.

    The planet's albedo, infrared temperature and emissivity are those of the
    time line's :class:`~pycanha.orbit.Planet`, and the Stefan-Boltzmann
    constant the mission's. At each position the planet sphere is laid on the
    grid's sample directions; each bin gets the mean radiosity of the planet
    seen through it (zero where it misses): ``sigma eps T^4`` for infrared and
    ``albedo * S * max(0, cos)`` for reflected sunlight, ``S`` the time line's
    solar constant and ``cos`` the Sun's elevation at the point seen. Samples
    on the limb count with the share of their solid angle the planet covers.
    The loads are the maps times these vectors.

    Speed: a planet of uniform albedo and temperature is folded for blocks of
    positions at once (only the grid's cells near the planet's disc are
    examined, a view shared by many positions -- a nadir-pointed circular
    orbit -- is one matrix product). Surface maps are read position by
    position, ``chunk`` positions at a time.

    From inside the planet's shadow only its night side is in view, so the
    albedo there comes out as zero from the geometry itself.

    The result is exact for a map whose response is uniform within each bin;
    otherwise the error is of the order of the response's variation across
    the bins the limb or the terminator crosses.

    Raises ValueError when a position is not finite or not outside the planet.
    """
    if chunk < 1:
        msg = f"chunk must be at least 1, got {chunk}"
        raise ValueError(msg)
    planet = timeline.planet
    temperature, albedo = planet.ir_temperature, planet.albedo
    need_ir = maps.infrared is not None and not _is_zero(temperature)
    need_alb = maps.solar is not None and not _is_zero(albedo)
    if not need_ir and not need_alb:
        return PlanetLoads(infrared=None, albedo=None)
    centre = timeline.planet_centre_body
    if not np.all(np.isfinite(centre)) or np.any(np.linalg.norm(centre, axis=1) <= planet.radius):
        msg = "every position must be finite and outside the planet"
        raise ValueError(msg)
    sun_body = timeline.to_body(unit(timeline.sun_position))
    emitted = timeline.stefan_boltzmann * planet.ir_emissivity
    # a band's map with its tabled rows below, so both come out of one product
    ir_map = _stacked(maps, "infrared") if need_ir else None
    solar_map = _stacked(maps, "solar") if need_alb else None
    q_ir: NDArray[np.float64] | None
    q_alb: NDArray[np.float64] | None
    if not isinstance(temperature, SurfaceMap) and not isinstance(albedo, SurfaceMap):
        fold_here = engine_fold() or fold
        q_ir, q_alb = fold_here(
            _grid_samples(maps.grid),
            centre=centre,
            sun_body=sun_body,
            radius=planet.radius,
            infrared=ir_map,
            solar=solar_map,
            ir_flux=emitted * float(temperature) ** 4,
            albedo_flux=float(albedo) * np.asarray(timeline.solar_constant),
        )
    else:
        q_ir = None if ir_map is None else np.zeros((len(timeline), sparse_shape(ir_map)[0]))
        q_alb = None if solar_map is None else np.zeros((len(timeline), sparse_shape(solar_map)[0]))
        _fold_by_view(timeline, maps, chunk, centre, sun_body, emitted, q_ir, q_alb)
    return PlanetLoads(
        infrared=None if q_ir is None else _split(timeline, maps, "infrared", q_ir),
        albedo=None if q_alb is None else _split(timeline, maps, "solar", q_alb),
    )


def _grid_samples(grid: DirectionGrid) -> GridSamples:
    return GridSamples(
        directions=grid.directions,
        share=grid._share,
        radius=grid.sample_radius_rad,
        cos_radius=grid._cos_radius,
        sin_radius=grid._sin_radius,
        bins=grid.bins,
        n_bins=grid.n_bins,
    )


def _fold_by_view(
    timeline: Timeline,
    maps: DirectionMaps,
    chunk: int,
    centre: NDArray[np.float64],
    sun_body: NDArray[np.float64],
    emitted: float,
    q_ir: NDArray[np.float64] | None,
    q_alb: NDArray[np.float64] | None,
) -> None:
    """The fold view by view, position by position: what surface maps need, and the reference.

    Each band's map is taken with its tabled rows below it (``_stacked``), as
    the rows of ``q_ir`` and ``q_alb`` are.
    """
    ir_map = None if q_ir is None else _stacked(maps, "infrared")
    solar_map = None if q_alb is None else _stacked(maps, "solar")
    planet = timeline.planet
    temperature, albedo = planet.ir_temperature, planet.albedo
    mapped = _MapReader(timeline, both_bands=q_ir is not None and q_alb is not None)

    # positions that see the planet from the same body-frame place share a view
    _, group = np.unique(np.round(centre, 3), axis=0, return_inverse=True)
    order = np.argsort(group.reshape(-1), kind="stable")
    bounds = np.flatnonzero(np.diff(group.reshape(-1)[order])) + 1
    for members in np.split(order, bounds):
        view = _planet_view(maps.grid, centre[members[0]], planet.radius)
        if view.seen.size == 0:
            continue
        if q_ir is not None and not isinstance(temperature, SurfaceMap):
            flux_one = np.full(view.seen.size, emitted * float(temperature) ** 4)
            q_ir[members] = ir_map @ (view.aggregate @ flux_one)
        # both bands chunk by chunk, so that a map located for one is reused by the other
        for part in np.array_split(members, max(1, math.ceil(members.size / chunk))):
            if q_ir is not None and isinstance(temperature, SurfaceMap):
                flux = emitted * mapped(temperature, view, part, "infrared", 4)
                q_ir[part] = (ir_map @ (view.aggregate @ flux)).T
            if q_alb is not None:
                cos = np.clip(view.normal_body @ sun_body[part].T, 0.0, None)
                radiosity = cos * timeline.solar_constant[part][None, :]
                if isinstance(albedo, SurfaceMap):
                    radiosity *= mapped(albedo, view, part, "solar", 1)
                else:
                    radiosity *= float(albedo)
                q_alb[part] = (solar_map @ (view.aggregate @ radiosity)).T
            mapped.clear()
