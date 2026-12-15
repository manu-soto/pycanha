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
  plates and spheres; a ray-traced provider plugs in through the same
  interface.
* :func:`planet_loads` -- the infrared and albedo loads over a time line, with
  the planet's albedo and temperature taken from the mission's
  :class:`~pycanha.orbit.Planet`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np
from scipy.sparse import csr_matrix

from ._geometry import unit
from .bodies import SurfaceMap
from .eclipse import cap_overlap_rad
from .loads import NodeLoads

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from .timeline import Timeline

__all__ = [
    "AnalyticMapProvider",
    "DirectionGrid",
    "DirectionMaps",
    "MapProvider",
    "PlanetLoads",
    "Plate",
    "Sphere",
    "planet_loads",
]

#: The two bands of a direction map: planet infrared emission and reflected sunlight.
_BANDS = ("infrared", "solar")

_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
_INVERSE_GOLDEN_RATIO = (math.sqrt(5.0) - 1.0) / 2.0


def _check_band(band: str) -> None:
    if band not in _BANDS:
        msg = f"band is one of {_BANDS}, got {band!r}"
        raise ValueError(msg)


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


@dataclass(frozen=True, eq=False, kw_only=True)
class DirectionMaps:
    """Direction maps of some nodes on a grid, one sparse matrix per band.

    ``infrared[k, b]`` and ``solar[k, b]`` [m^2] are the power node
    ``nodes[k]`` absorbs per unit radiosity [W/m^2] of a diffuse surface that
    fills bin ``b`` as seen from the spacecraft. A band the maps were not made
    for is ``None``.
    """

    grid: DirectionGrid
    nodes: NDArray[np.int64]
    infrared: csr_matrix | None = None
    solar: csr_matrix | None = None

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

    def band(self, name: str) -> csr_matrix:
        """The map of one band, ``"infrared"`` or ``"solar"``."""
        _check_band(name)
        m: csr_matrix | None = getattr(self, name)
        if m is None:
            msg = f"these maps have no {name} band"
            raise ValueError(msg)
        return m


class MapProvider(Protocol):
    """Produces the direction maps of a spacecraft for the bands asked for.

    The analytic provider here computes them in closed form; a ray-traced
    provider returns the per-node escape-direction tallies of an exchange
    trace in the same form, with a :class:`DirectionGrid` that bins
    directions as its tally does (:meth:`DirectionGrid.from_binning`).
    """

    def direction_maps(self, bands: Sequence[str] = _BANDS) -> DirectionMaps:
        """The maps of the given bands (``"infrared"``, ``"solar"``)."""
        ...


@dataclass(frozen=True, kw_only=True)
class Plate:
    """A flat element of area ``area`` [m^2] facing ``normal`` (body frame).

    Absorptances are per band: infrared (for planet emission) and solar (for
    albedo). A two-sided plate absorbs on both faces.
    """

    node: int
    normal: tuple[float, float, float]
    area: float
    absorptance_infrared: float = 1.0
    absorptance_solar: float = 1.0
    two_sided: bool = False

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
    """A sphere of radius ``radius`` [m]: the same cross-section from every direction."""

    node: int
    radius: float
    absorptance_infrared: float = 1.0
    absorptance_solar: float = 1.0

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
    Elements of the same node add up.
    """

    grid: DirectionGrid
    elements: Sequence[Plate | Sphere]

    def direction_maps(self, bands: Sequence[str] = _BANDS) -> DirectionMaps:
        """The maps of the given bands (``"infrared"``, ``"solar"``)."""
        nodes = np.unique(np.array([e.node for e in self.elements], dtype=np.int64))
        row = np.searchsorted(nodes, [e.node for e in self.elements])
        out: dict[str, csr_matrix] = {}
        g = self.grid
        for band in bands:
            _check_band(band)
            dense = np.zeros((nodes.size, g.n_bins))
            for k, element in zip(row, self.elements, strict=True):
                per_sample = g.weights * element.response(g.directions, band) / math.pi
                dense[k] += np.bincount(g.bins, per_sample, minlength=g.n_bins)
            out[band] = csr_matrix(dense)
        return DirectionMaps(
            grid=g, nodes=nodes, infrared=out.get("infrared"), solar=out.get("solar")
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

    Speed: positions that see the planet from the same place in the body frame
    (a nadir-pointed circular orbit, for instance) share one geometric view and
    cost little each; when that place changes at every position (an inertial
    or Sun-pointed body, an eccentric orbit) each position pays for its own
    view over all the grid's samples, and surface maps are read per position.
    ``chunk`` positions are aggregated at a time.

    From inside the planet's shadow only its night side is in view, so the
    albedo there comes out as zero from the geometry itself.

    The result is exact for a map whose response is uniform within each bin;
    otherwise the error is of the order of the response's variation across
    the bins the limb or the terminator crosses.
    """
    if chunk < 1:
        msg = f"chunk must be at least 1, got {chunk}"
        raise ValueError(msg)
    planet = timeline.planet
    temperature, albedo = planet.ir_temperature, planet.albedo
    need_ir = maps.infrared is not None and not _is_zero(temperature)
    need_alb = maps.solar is not None and not _is_zero(albedo)
    q_ir = np.zeros((len(timeline), maps.nodes.size)) if need_ir else None
    q_alb = np.zeros((len(timeline), maps.nodes.size)) if need_alb else None
    if q_ir is None and q_alb is None:
        return PlanetLoads(infrared=None, albedo=None)
    centre = timeline.planet_centre_body
    sun_body = timeline.to_body(unit(timeline.sun_position))
    emitted = timeline.stefan_boltzmann * planet.ir_emissivity
    mapped = _MapReader(timeline, both_bands=need_ir and need_alb)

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
            q_ir[members] = maps.band("infrared") @ (view.aggregate @ flux_one)
        # both bands chunk by chunk, so that a map located for one is reused by the other
        for part in np.array_split(members, max(1, math.ceil(members.size / chunk))):
            if q_ir is not None and isinstance(temperature, SurfaceMap):
                flux = emitted * mapped(temperature, view, part, "infrared", 4)
                q_ir[part] = (maps.band("infrared") @ (view.aggregate @ flux)).T
            if q_alb is not None:
                solar_map = maps.band("solar")
                cos = np.clip(view.normal_body @ sun_body[part].T, 0.0, None)
                radiosity = cos * timeline.solar_constant[part][None, :]
                if isinstance(albedo, SurfaceMap):
                    radiosity *= mapped(albedo, view, part, "solar", 1)
                else:
                    radiosity *= float(albedo)
                q_alb[part] = (solar_map @ (view.aggregate @ radiosity)).T
            mapped.clear()
    return PlanetLoads(
        infrared=None if q_ir is None else NodeLoads._own(timeline.time, maps.nodes, q_ir),
        albedo=None if q_alb is None else NodeLoads._own(timeline.time, maps.nodes, q_alb),
    )
