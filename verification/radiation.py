"""Ray-traced radiation: view factors, exchange factors and absorbed sunlight."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import quad

import pycanha as pc
from pycanha import gmm
from pycanha import radiative as rad
from pycanha.tmm import Node

from .checks import Case, Check, traced
from .conduction import boundary, solve_steady

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

SEED = 2026
CELLS = 6  # face pairs along each side of a surface
FULL_TURN = 2.0 * math.pi

type Primitive = gmm.Rectangle | gmm.Disc | gmm.Sphere


@dataclass(frozen=True)
class Surface:
    """One isothermal surface: a primitive, its node, the side that radiates and its finish."""

    node: int
    primitive: Primitive
    side: gmm.ActiveSide = gmm.ActiveSide.SIDE1
    emissivity: float = 1.0
    absorptivity: float = 1.0
    specular: float = 0.0  # share of the sunlight reflected as by a mirror


class Enclosure:
    """The ray-tracing scene of a few surfaces and what its traces give per node."""

    def __init__(self, surfaces: Sequence[Surface], rays: int) -> None:
        self.model = gmm.GeometryModel("enclosure")
        cuts = list(np.linspace(0.0, 1.0, CELLS + 1))
        for index, surface in enumerate(surfaces):
            mesh = gmm.ThermalMesh(cuts, cuts)
            mesh.node1_start = mesh.node2_start = surface.node
            mesh.node1_step = mesh.node2_step = 0
            mesh.radiative_active_side = surface.side
            optical = gmm.OpticalMaterial(
                f"finish_{index}",
                [surface.emissivity, 0.0, 0.0, surface.absorptivity, surface.specular, 0.0],
            )
            mesh.side1_optical = mesh.side2_optical = optical
            self.model.add(gmm.GeometryItem(f"surface_{index}", surface.primitive, mesh))
        self.scene = rad.RadiativeScene(
            rad.Device.create(), self.model.mesh_parts(), self.model.material_table()
        )
        self.settings = rad.TraceSettings()
        self.settings.rays_per_face = max(1, rays // CELLS**2)
        self.settings.max_bounces = 2000
        self.settings.seed = SEED
        self.areas = np.asarray(self.scene.face_areas())
        self.nodes = np.asarray(self.model.mesh.node_numbers)
        # face pairs in order, two faces each: which belong to the side that radiates
        sides = np.repeat([surface.side == gmm.ActiveSide.SIDE2 for surface in surfaces], CELLS**2)
        self.active = np.empty(self.nodes.size, dtype=bool)
        self.active[0::2], self.active[1::2] = ~sides, sides

    def faces(self, node: int) -> NDArray[np.int64]:
        return np.flatnonzero(self.active & (self.nodes == node))

    def area(self, node: int) -> float:
        return float(self.areas[self.faces(node)].sum())

    def view_factors(self) -> NDArray[np.float64]:
        """Extensive view factors between faces [m^2], both triangles, space last."""
        accumulator = rad.VfAccumulator(self.scene, rad.AccumConfig())
        self.scene.accumulate_vf(accumulator, self.settings)
        return self._square(accumulator.result().vf)

    def exchange_factors(self) -> NDArray[np.float64]:
        """Extensive infrared exchange factors between faces [m^2], as the view factors."""
        accumulator = rad.ExchangeAccumulator(self.scene, rad.Band.IR, rad.AccumConfig())
        self.scene.accumulate_exchange(accumulator, self.settings)
        return self._square(accumulator.result().factors)

    def _square(self, upper: object) -> NDArray[np.float64]:
        count = self.nodes.size
        dense = np.asarray(upper.toarray())  # type: ignore[attr-defined]
        faces = dense[:, :count]
        full = faces + faces.T - np.diag(np.diag(faces))
        return np.column_stack([full, dense[:, count + rad.space_column_offset]])

    def absorbed_sunlight(self, towards: Sequence[float]) -> NDArray[np.float64]:
        """Power per face [W] of 1 W/m^2 of sunlight that travels along ``towards``."""
        accumulator = rad.SolarAccumulator(self.scene)
        sun = rad.SolarState(np.asarray(towards, dtype=np.float64), 1.0)
        self.scene.accumulate_solar(sun, accumulator, self.settings)
        return np.asarray(accumulator.result().total)

    def share(
        self, factors: NDArray[np.float64], emitter: int, receiver: int | None, emissivity: float
    ) -> tuple[float, float]:
        """The factor from a node to another (``None``: space) [m^2] and its standard error.

        Each face sends the same number of rays; the share of them that arrives
        is a binomial proportion. The traces do better than that (their
        directions are a quasi-random sequence, and both ends of a pair count),
        so the error is an upper bound.
        """
        rows = self.faces(emitter)
        columns = [-1] if receiver is None else self.faces(receiver)
        per_face = factors[np.ix_(rows, columns)].sum(axis=1)
        emitted = emissivity * self.areas[rows]
        share = np.clip(per_face / emitted, 0.0, 1.0)
        variance = emitted**2 * share * (1.0 - share) / self.settings.rays_per_face
        return float(per_face.sum()), math.sqrt(float(variance.sum()))


def lost_area(enclosure: Enclosure, node: int, exact: float) -> float:
    """The share of its area a curved surface loses to its flat triangles."""
    return abs(1.0 - enclosure.area(node) / exact)


# ---------------------------------------------------------------------------- view factors


def perpendicular_rectangles(height: float, width: float) -> float:
    """C-14: rectangles of common edge 1, ``width`` deep (the emitter) and ``height`` high."""
    h2, w2 = height**2, width**2
    total = 1.0 + h2 + w2
    diagonal = math.sqrt(h2 + w2)
    logarithm = (
        math.log((1.0 + w2) * (1.0 + h2) / total)
        + w2 * math.log(w2 * total / ((1.0 + w2) * (w2 + h2)))
        + h2 * math.log(h2 * total / ((1.0 + h2) * (h2 + w2)))
    )
    return (
        width * math.atan(1.0 / width)
        + height * math.atan(1.0 / height)
        - diagonal * math.atan(1.0 / diagonal)
        + 0.25 * logarithm
    ) / (math.pi * width)


def coaxial_discs(r1: float, r2: float, distance: float) -> float:
    """C-41: from the disc of radius r1 to the parallel one of radius r2."""
    a, b = r1 / distance, r2 / distance
    x = 1.0 + (1.0 + b**2) / a**2
    return 0.5 * (x - math.sqrt(x**2 - 4.0 * (b / a) ** 2))


def element_to_sphere(cosine: float, distance: float) -> float:
    """From a small plate to a sphere, its horizon included.

    ``cosine`` is that of the angle between the plate's normal and the direction
    to the centre; ``distance`` is in radii of the sphere.
    """
    rim = math.sqrt(distance**2 - 1.0)
    if cosine * distance >= 1.0:
        return cosine / distance**2
    if cosine * distance <= -1.0:
        return 0.0
    cut = math.sqrt(1.0 - (distance * cosine) ** 2)
    angle = math.acos(-rim * cosine / math.sqrt(1.0 - cosine**2))
    return ((cosine * angle - rim * cut) / distance**2 + math.atan(cut / rim)) / math.pi


def two_spheres(r1: float, r2: float, gap: float) -> float:
    """C-137: from the sphere of radius r1 to that of radius r2, ``gap`` between surfaces."""
    between = r1 + r2 + gap

    def ring(angle: float) -> float:
        along, across = between - r1 * math.cos(angle), r1 * math.sin(angle)
        distance = math.hypot(along, across)
        cosine = (along * math.cos(angle) - across * math.sin(angle)) / distance
        return 0.5 * math.sin(angle) * element_to_sphere(cosine, distance / r2)

    return float(quad(ring, 0.0, math.pi, points=[0.5 * math.pi], epsabs=1e-12, limit=200)[0])


def sphere(centre: float, radius: float, *, top: float = 1.0) -> gmm.Sphere:
    """A sphere centred on the z axis, cut above ``top`` radii over its centre."""
    axis = (0.0, 0.0, centre + 1.0)
    return gmm.Sphere(
        (0.0, 0.0, centre), axis, (1.0, 0.0, centre), radius, -radius, top * radius, 0.0, FULL_TURN
    )


def view_factor_check(
    quantity: str,
    surfaces: Sequence[Surface],
    rays: int,
    reference: float,
    exact_areas: Sequence[float] = (),
) -> Check:
    enclosure = Enclosure(surfaces, rays)
    value, error = enclosure.share(enclosure.view_factors(), 1, 2, 1.0)
    lost = sum(lost_area(enclosure, n, area) for n, area in enumerate(exact_areas, start=1))
    area = enclosure.area(1)
    return traced(quantity, value / area, reference, error / area, tessellation=lost)


def run_view_factors(rays: int) -> list[Check]:
    side1 = gmm.ActiveSide.SIDE1
    side2 = gmm.ActiveSide.SIDE2
    floor = gmm.Rectangle((0, 0, 0), (1, 0, 0), (0, 2, 0))  # normal +z, 2 deep
    wall = gmm.Rectangle((0, 0, 0), (1, 0, 0), (0, 0, 0.5))  # normal -y, 0.5 high
    r1, r2, distance = 1.0, 2.0, 1.5
    small = gmm.Disc((0, 0, 0), (0, 0, 1), (1, 0, 0), 0.0, r1, 0.0, FULL_TURN)
    large = gmm.Disc((0, 0, distance), (0, 0, 2.5), (1, 0, distance), 0.0, r2, 0.0, FULL_TURN)
    return [
        view_factor_check(
            "rectangles with a common edge",
            [Surface(1, floor), Surface(2, wall, side2)],
            rays,
            perpendicular_rectangles(0.5, 2.0),
        ),
        view_factor_check(
            "coaxial discs",
            [Surface(1, small), Surface(2, large, side2)],
            rays,
            coaxial_discs(r1, r2, distance),
            [math.pi * r1**2, math.pi * r2**2],
        ),
        view_factor_check(
            "equal spheres one radius apart",
            [Surface(1, sphere(0.0, 1.0), side1), Surface(2, sphere(3.0, 1.0), side1)],
            rays,
            two_spheres(1.0, 1.0, 1.0),
            [4.0 * math.pi, 4.0 * math.pi],
        ),
    ]


# ---------------------------------------------------------------------------- spherical cavity


def cavity_emissivity(emissivity: float, opening: float) -> float:
    """What a spherical cavity emits over what a black disc in its opening would.

    What leaves any point of the wall lands evenly on the whole sphere, so the
    share (1 + cos(opening)) / 2 of it meets the wall again, however many times.
    """
    return emissivity / (1.0 - 0.5 * (1.0 - emissivity) * (1.0 + math.cos(opening)))


def run_spherical_cavity(rays: int) -> list[Check]:
    checks = []
    for emissivity, degrees in ((0.5, 30.0), (0.1, 30.0), (0.1, 60.0)):
        opening = math.radians(degrees)
        wall = sphere(0.0, 1.0, top=math.cos(opening))
        enclosure = Enclosure([Surface(1, wall, gmm.ActiveSide.SIDE2, emissivity)], rays)
        value, error = enclosure.share(enclosure.exchange_factors(), 1, None, emissivity)
        disc = math.pi * math.sin(opening) ** 2
        checks.append(
            traced(
                f"apparent emissivity, wall {emissivity}, opening {degrees:.0f}°",
                value / disc,
                cavity_emissivity(emissivity, opening),
                error / disc,
                tessellation=lost_area(enclosure, 1, FULL_TURN * (1.0 + math.cos(opening))),
            )
        )
    return checks


# ---------------------------------------------------------------------------- specular V-groove


def groove_absorptivity(wall: float, angle: float, tilt: float) -> float:
    """A mirror V-groove, wholly lit (tilt up to half its angle), as the sum of its reflections.

    Unfolded, a ray that meets the first wall at the angle ``b1`` meets the k-th
    at ``b1 + (k - 1) angle``, at ``sin(b1) / sin(bk)`` times its first distance
    from the edge. The share of the light with a k-th reflection is the one
    that is still inside the wall there.
    """

    def panel(lean: float) -> float:
        first = 0.5 * angle + lean
        meeting, absorbed, share, reflections = first, 0.0, 1.0, 0
        while meeting < math.pi and share > 0.0:
            share = min(share, math.sin(meeting) / math.sin(first))
            absorbed += wall * (1.0 - wall) ** reflections * share
            meeting += angle
            reflections += 1
        return absorbed * math.sin(first)

    return (panel(tilt) + panel(-tilt)) / (2.0 * math.cos(tilt) * math.sin(0.5 * angle))


def run_v_groove(rays: int) -> list[Check]:
    checks = []
    for wall, angle_deg, tilt_deg in ((0.2, 40.0, 0.0), (0.2, 40.0, 10.0), (0.05, 25.0, 5.0)):
        angle, tilt = math.radians(angle_deg), math.radians(tilt_deg)
        x, z = math.sin(0.5 * angle), math.cos(0.5 * angle)
        # the edge of the groove along y; the light has no y component, so the
        # reflections stay in the plane of the drawing and the ends lose nothing
        finish = {"absorptivity": wall, "specular": 1.0 - wall}
        left = gmm.Rectangle((0, 0, 0), (0, 1, 0), (-x, 0, z))
        right = gmm.Rectangle((0, 0, 0), (0, 1, 0), (x, 0, z))
        enclosure = Enclosure(
            [
                Surface(1, left, gmm.ActiveSide.SIDE1, **finish),
                Surface(2, right, gmm.ActiveSide.SIDE2, **finish),
            ],
            rays,
        )
        absorbed = enclosure.absorbed_sunlight((math.sin(tilt), 0.0, -math.cos(tilt)))
        entering = 2.0 * x * math.cos(tilt)
        # A ray carries the light its face receives and leaves between none and
        # all of it: the variance is at most a quarter of the square.
        received = np.array([math.sin(0.5 * angle + lean) for lean in (tilt, -tilt)])
        error = 0.5 * math.sqrt(float((received**2).sum()) / rays)
        checks.append(
            traced(
                f"apparent absorptivity, wall {wall}, {angle_deg:.0f}° groove, "
                f"light at {tilt_deg:.0f}°",
                float(absorbed.sum()) / entering,
                groove_absorptivity(wall, angle, tilt),
                error / entering,
            )
        )
    return checks


# ---------------------------------------------------------------------------- radiation shield


def concentric_coupling(r1: float, e1: float, r2: float, e2: float) -> float:
    """Exchange factor [m^2] between grey diffuse concentric spheres, r1 inside r2."""
    a1, a2 = (4.0 * math.pi * r**2 for r in (r1, r2))
    return a1 / (1.0 / e1 + a1 / a2 * (1.0 / e2 - 1.0))


def run_radiation_shield(rays: int) -> list[Check]:
    """A shell between two spheres: traced couplings, then the temperature it settles at."""
    radii, emissivity = (0.5, 0.75, 1.0), (0.8, 0.05, 0.6)
    hot, cold = 400.0, 200.0
    side1, side2 = gmm.ActiveSide.SIDE1, gmm.ActiveSide.SIDE2
    lost = 0.0
    couplings: list[tuple[float, float, float]] = []  # value, reference, accepted error
    for inner, outer in ((0, 1), (1, 2)):
        enclosure = Enclosure(
            [
                Surface(1, sphere(0.0, radii[inner]), side1, emissivity[inner]),
                Surface(2, sphere(0.0, radii[outer]), side2, emissivity[outer]),
            ],
            rays,
        )
        value, error = enclosure.share(enclosure.exchange_factors(), 1, 2, emissivity[inner])
        reference = concentric_coupling(
            radii[inner], emissivity[inner], radii[outer], emissivity[outer]
        )
        spheres = ((1, inner), (2, outer))
        lost = max(
            lost,
            sum(lost_area(enclosure, n, 4.0 * math.pi * radii[k] ** 2) for n, k in spheres),
        )
        couplings.append((value, reference, error))

    model = pc.ThermalModel("shield")
    shield = Node(2)
    shield.T = 300.0
    model.tmm.add_node(shield)
    boundary(model, 1, hot)
    boundary(model, 3, cold)
    model.tmm.add_radiative_coupling(1, 2, couplings[0][0])
    model.tmm.add_radiative_coupling(2, 3, couplings[1][0])
    solve_steady(model)

    (g1, e1), (g2, e2) = ((reference, error) for _, reference, error in couplings)
    exact = ((g1 * hot**4 + g2 * cold**4) / (g1 + g2)) ** 0.25
    # dT/T = d(T^4)/T^4 / 4, with the relative errors of the two couplings
    slope = g1 * g2 * (hot**4 - cold**4) / (4.0 * exact**3 * (g1 + g2) ** 2)
    return [
        traced("coupling inside", *couplings[0], "m²", tessellation=lost),
        traced("coupling outside", *couplings[1], "m²", tessellation=lost),
        traced(
            "temperature of the shield",
            model.tmm.nodes.get_T(2),
            exact,
            slope * (math.hypot(e1 / g1, e2 / g2) + lost),
            "K",
        ),
    ]


HOWELL = "Howell, A Catalog of Radiation Heat Transfer Configuration Factors (thermalradiation.net)"

CASES = (
    Case(
        "radiation.view_factors",
        "View factors between rectangles, discs and spheres",
        f"{HOWELL}: C-14, C-41 and C-137, the last by quadrature of the plate-to-sphere factor",
        run_view_factors,
        needs_gpu=True,
    ),
    Case(
        "radiation.spherical_cavity",
        "Emission of a grey spherical cavity through its opening",
        "Sparrow and Jonsson, Absorption and Emission Characteristics of Diffuse Spherical "
        "Enclosures, NASA TN D-1289, 1962",
        run_spherical_cavity,
        needs_gpu=True,
    ),
    Case(
        "radiation.v_groove",
        "Sunlight absorbed by a V-groove with mirror walls",
        "Mulford, Collins, Farnsworth, Jones and Iverson, Int. J. Heat Mass Transfer 124 (2018) "
        "168-176, eq. 6, here as the sum of its reflections",
        run_v_groove,
        needs_gpu=True,
    ),
    Case(
        "radiation.shield",
        "Radiation shield between two concentric spheres",
        "Lienhard and Lienhard, A Heat Transfer Textbook, section 10.4 (grey bodies)",
        run_radiation_shield,
        needs_gpu=True,
    ),
)
