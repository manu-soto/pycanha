"""A spacecraft in sunlight and in orbit, from the environment to the temperatures."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

import pycanha as pc
from pycanha import orbit as orb
from pycanha.tmm import Node

from .checks import Case, Check, converging, root, traced
from .conduction import STEFAN_BOLTZMANN, boundary, solve_steady
from .radiation import Enclosure, Surface, lost_area, sphere

if TYPE_CHECKING:
    from numpy.typing import NDArray

SOLAR_CONSTANT = 1361.0  # [W/m^2]
EMISSIVITY, ABSORPTIVITY = 0.8, 0.2  # white paint
SPACE = 99  # node number

# ---------------------------------------------------------------------------- sphere in sunlight


def run_sunlit_sphere(rays: int) -> list[Check]:
    """Sunlight and emission are both traced; the temperature comes from the network."""
    finish = Surface(1, sphere(0.0, 1.0), emissivity=EMISSIVITY, absorptivity=ABSORPTIVITY)
    enclosure = Enclosure([finish], rays)
    absorbed = enclosure.absorbed_sunlight((1.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0)).sum()
    coupling, _ = enclosure.share(enclosure.exchange_factors(), 1, None, EMISSIVITY)

    model = pc.ThermalModel("sphere")
    node = Node(1)
    node.T = 300.0
    node.qs = SOLAR_CONSTANT * float(absorbed)
    model.tmm.add_node(node)
    boundary(model, SPACE, 0.0)
    model.tmm.add_radiative_coupling(1, SPACE, coupling)
    solve_steady(model)

    lost = lost_area(enclosure, 1, 4.0 * math.pi)
    # what a ray of a face carries is between nothing and all that its area can take
    face_areas = enclosure.areas[enclosure.faces(1)]
    per_face = 0.5 * ABSORPTIVITY * face_areas / math.sqrt(enclosure.settings.rays_per_face)
    error = float(np.linalg.norm(per_face))
    reference = ABSORPTIVITY * math.pi
    temperature = (ABSORPTIVITY * SOLAR_CONSTANT / (4.0 * EMISSIVITY * STEFAN_BOLTZMANN)) ** 0.25
    return [
        traced("sunlight absorbed per W/m²", float(absorbed), reference, error, "m²",
               tessellation=lost),
        traced("temperature", model.tmm.nodes.get_T(1), temperature,
               0.25 * temperature * error / reference, "K", tessellation=lost),
    ]  # fmt: skip


# ---------------------------------------------------------------------------- eclipse cycle

PLANET_RADIUS = 6.378e6  # [m]
PLANET_GRAVITY = 3.986e14  # [m^3/s^2]
PLANET_TEMPERATURE = 255.0  # [K]
SPHERE_RADIUS = 0.2  # [m]
CAPACITY = 5000.0  # [J/K]
#: Half the arc of the orbit in shadow [deg]. It sets the altitude (about 525 km)
#: and puts both ends of the shadow on sixteenths of the orbit, where a time step ends.
SHADOW_HALF_ARC = 67.5
ORBITS = 20  # about 21 time constants: nothing is left of the start


def after(start: float, seconds: float, power: float) -> float:
    """The temperature ``seconds`` after ``start`` with the constant heat ``power`` [W].

    With x = T / Te and Te where the power is balanced, dt = tau dx / (1 - x^4),
    which integrates to an arctangent and a logarithm.
    """
    radiance = EMISSIVITY * 4.0 * math.pi * SPHERE_RADIUS**2 * STEFAN_BOLTZMANN
    settled = (power / radiance) ** 0.25

    def elapsed(temperature: float) -> float:
        x = temperature / settled
        return 0.5 * math.atan(x) + 0.25 * math.log(abs((1.0 + x) / (1.0 - x)))

    target = elapsed(start) + seconds * radiance * settled**3 / CAPACITY
    near = settled + 1e-9 * (start - settled)
    return root(lambda t: elapsed(t) - target, start, near)


def eclipse_cycle_exact(
    day: float, night: float, sunlit: float, dark: float
) -> tuple[float, float]:
    """The temperatures in the middle of the sunlight and of the shadow, repeating every orbit.

    ``day`` and ``night`` are their durations [s], ``sunlit`` and ``dark`` the
    heat absorbed in each [W].
    """
    warmest = root(lambda t: after(after(t, night, dark), day, sunlit) - t, 200.0, 300.0)
    coldest = after(warmest, night, dark)
    return after(coldest, 0.5 * day, sunlit), after(warmest, 0.5 * night, dark)


class SphereInSunlight:
    """What the sphere absorbs at 1 W/m^2, the same from every direction."""

    nodes = np.array([1])

    def __call__(self, _direction: NDArray[np.float64], /) -> NDArray[np.float64]:
        return np.array([ABSORPTIVITY * math.pi * SPHERE_RADIUS**2])


def orbit_loads() -> orb.OrbitalLoads:
    ratio = math.sin(math.radians(SHADOW_HALF_ARC))  # planet radius over orbit radius
    mission = orb.Mission(
        planet=orb.Planet(
            radius=PLANET_RADIUS, mu=PLANET_GRAVITY, ir_temperature=PLANET_TEMPERATURE
        ),
        sun=orb.Sun(constant=SOLAR_CONSTANT, infinitely_far=True),
        orbit=orb.Keplerian(perigee_altitude=PLANET_RADIUS * (1.0 / ratio - 1.0)),
        attitude=orb.Pointing(primary=("+Z", "nadir"), secondary=("+X", "velocity")),
        eclipse=orb.EclipseModel.CYLINDRICAL,
    )
    timeline = mission.timeline(anomalies=orb.grid(0.0, 360.0, step=10.0), eclipse_offset=1e-4)
    maps = orb.AnalyticMapProvider(
        grid=orb.DirectionGrid.lat_long(n_longitude=720, n_latitude=360),
        elements=[orb.Sphere(node=1, radius=SPHERE_RADIUS, absorptance_infrared=EMISSIVITY)],
    ).direction_maps()
    return orb.orbital_loads(timeline, maps, sunlight=orb.Sunlight(SphereInSunlight()))


def eclipse_cycle(loads: orb.OrbitalLoads, period: float, steps: int) -> tuple[float, float]:
    """Temperatures at noon and in the middle of the shadow of the last orbit.

    Not at the ends of the shadow: a time step sees half the sunlight at the
    instant where it is cut, so the temperature there is a quarter of a step of
    sunlight away and the next step gives it back.
    """
    model = pc.ThermalModel("orbit")
    node = Node(1)
    node.T = 280.0
    node.C = CAPACITY
    model.tmm.add_node(node)
    boundary(model, SPACE, 0.0)
    area = 4.0 * math.pi * SPHERE_RADIUS**2
    model.tmm.add_radiative_coupling(1, SPACE, EMISSIVITY * area)
    loads.write(model)
    solver = model.solvers.transient.crank_nicolson
    solver.tolerance = 1e-9
    solver.max_iterations = 100
    solver.set_simulation_time(0.0, ORBITS * period, period / steps, period / 16.0)
    solver.initialize()
    solver.solve()
    if not solver.converged:
        msg = "a time step did not converge"
        raise RuntimeError(msg)
    column = model.tmm.nodes.get_idx_from_node_num(1)
    history = np.asarray(solver.output_model.T.values)[:, column]
    return float(history[-1]), float(history[-9])


def run_eclipse_cycle(_rays: int) -> list[Check]:
    loads = orbit_loads()
    ratio = math.sin(math.radians(SHADOW_HALF_ARC))
    period = 2.0 * math.pi * math.sqrt((PLANET_RADIUS / ratio) ** 3 / PLANET_GRAVITY)
    shadow = SHADOW_HALF_ARC / 180.0
    sunlight = ABSORPTIVITY * math.pi * SPHERE_RADIUS**2 * SOLAR_CONSTANT
    sees_planet = 0.5 * (1.0 - math.sqrt(1.0 - ratio**2))
    infrared = (
        EMISSIVITY * 4.0 * math.pi * SPHERE_RADIUS**2 * sees_planet
        * STEFAN_BOLTZMANN * PLANET_TEMPERATURE**4
    )  # fmt: skip
    noon, midnight = eclipse_cycle_exact(
        (1.0 - shadow) * period, shadow * period, sunlight + infrared, infrared
    )
    runs = [eclipse_cycle(loads, period, steps) for steps in (16, 32, 64)]
    return [
        *converging("temperature at noon", [warm for warm, _ in runs], noon, "K"),
        *converging("temperature in mid-eclipse", [cold for _, cold in runs], midnight, "K"),
    ]


CASES = (
    Case(
        "orbit.sunlit_sphere",
        "Isothermal white sphere in sunlight, far from any planet",
        "Heat balance of a sphere, T^4 = alpha S / (4 epsilon sigma)",
        run_sunlit_sphere,
        needs_gpu=True,
    ),
    Case(
        "orbit.eclipse_cycle",
        "Isothermal sphere in a low orbit with eclipses, once every orbit is the same",
        "Exact by integration of C dT/dt = Q - g T^4 with Q constant in sunlight and in shadow; "
        "shadow and planet view factor of a sphere in closed form",
        run_eclipse_cycle,
    ),
)
