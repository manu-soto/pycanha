#!/usr/bin/env python3
"""Synthetic speed benchmarks of pycanha: a thermal network of N nodes, a spacecraft
scene of N faces and an orbit, driven through pycanha's public API. See README.md.

    python benchmarks/run.py [--size smoke|small|medium|large] [--nodes N] [--faces N]
                             [--case TEXT]... [--repeat R] [--json FILE] [--label TEXT]
                             [--list] [--smoke]

The Python twin of pycanha-core's ``benchmark/`` suite: the same cases, sizes,
command line and report (schema "pycanha-benchmarks/1", read by compare.py), and
the same synthetic problems -- the network of a given size is the same network
as in the C++ suite, drawn from the same fixed sequence, so their steady-state
mean temperatures can be compared. Where the C++ suite calls the core directly,
this one goes through pycanha the way a user script does, so it also times
pycanha's Python layer and the bindings.

Importable: :func:`run_benchmarks` runs the selected cases and returns the report.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import statistics
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field
from functools import cache
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import pycanha as pc
from pycanha import gmm
from pycanha import radiative as rad
from pycanha.tmm import Node, NodeAttribute, NodeType

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

SCHEMA = "pycanha-benchmarks/1"

# ---------------------------------------------------------------------------- harness


@dataclass
class Sizes:
    """Problem sizes of one run (the presets of pycanha-core's suite)."""

    name: str = "medium"
    lattice_side: int = 20  # network: side^3 nodes
    transient_steps: int = 100  # network: Crank-Nicolson steps
    fins: int = 3  # scene: fins inside the open box
    mesh_divisions: int = 25  # scene: divisions per plate side
    rays_per_face: int = 1_000
    orbit_positions: int = 12  # orbit: positions per period
    orbit_rays_per_face: int = 200


def preset(name: str) -> Sizes | None:
    """The sizes called ``name`` (smoke, small, medium, large), or ``None``."""
    sizes = Sizes(name=name)
    if name == "smoke":
        sizes.lattice_side = 4
        sizes.transient_steps = 5
        sizes.fins = 1
        sizes.mesh_divisions = 2
        sizes.rays_per_face = 200
        sizes.orbit_positions = 2
        sizes.orbit_rays_per_face = 200
    elif name == "small":
        sizes.lattice_side = 10
        sizes.transient_steps = 50
        sizes.mesh_divisions = 8
        sizes.rays_per_face = 500
        sizes.orbit_positions = 4
    elif name == "large":
        sizes.lattice_side = 40
        sizes.mesh_divisions = 56
        sizes.orbit_positions = 24
    elif name != "medium":
        return None
    return sizes


def _round(value: float) -> int:
    """Nearest whole number, halves away from zero (C++ ``std::lround``) for value >= 0."""
    return math.floor(value + 0.5)


def scale_to(sizes: Sizes, nodes: int, faces: int) -> None:
    """Set the network to about ``nodes`` nodes and the scene to about ``faces`` faces (0 keeps)."""
    if nodes > 0:
        sizes.lattice_side = max(2, _round(math.cbrt(nodes)))
    if faces > 0:
        # Faces = 2 sides x divisions^2 x (5 walls + fins).
        plates = 2.0 * (5.0 + sizes.fins)
        sizes.mesh_divisions = max(1, _round(math.sqrt(faces / plates)))


@dataclass(frozen=True)
class Measurement:
    """One timed run of a case."""

    seconds: float
    result: float  # checksum of the work, named by Case.result_name
    size: float  # actual problem size (nodes, faces, positions)


class CheckFailedError(Exception):
    """A failed consistency check of a case."""


@dataclass(frozen=True)
class Case:
    name: str  # "family.case", e.g. "network.transient"
    description: str
    size_unit: str  # "nodes", "faces", "positions"
    result_name: str  # what Measurement.result is
    run: Callable[[Sizes], Measurement]
    needs_gpu: bool = False  # skipped without a ray-tracing device
    # A reason to skip the case on this installation, or None when it can run.
    missing: Callable[[], str | None] | None = None


@dataclass
class CaseReport:
    case: Case
    status: str = "ok"  # "ok", "skipped" or "failed"
    note: str = ""
    runs: list[Measurement] = field(default_factory=list)

    def min_seconds(self) -> float:
        return min((run.seconds for run in self.runs), default=0.0)

    def median_seconds(self) -> float:
        return statistics.median(run.seconds for run in self.runs) if self.runs else 0.0


# ---------------------------------------------------------------------------- network
#
# side^3 diffusive nodes on a cubic lattice plus one boundary node for deep space:
# conduction between neighbours (3 couplings per node), radiation inside the block
# to the nodes two cells away and to the face diagonals (6 per node), the outer
# nodes radiate to space with a total area that grows with the volume, so the
# temperatures stay near 250 K at any size. One node in ten has no capacity, one in
# five dissipates. Every value comes from SplitMix64 seeded with 0x5EED + side, drawn
# in the order of pycanha-core's benchmark/network.cpp: the same size gives the same
# network there and here.

SPACE_TEMPERATURE = 3.0  # [K]
TIME_STEP = 10.0  # [s]
STEPS_PER_OUTPUT = 10
LOAD_FRACTION_CHECK = 1e-3  # steady energy balance
STEFAN_BOLTZMANN = 5.670374419e-8  # [W m^-2 K^-4], the core's STF_BOLTZ

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX_1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX_2 = np.uint64(0x94D049BB133111EB)

# (dx, dy, dz, conductive) of the couplings that leave a node towards larger
# coordinates, in the order they are drawn.
_OFFSETS = (
    (1, 0, 0, True),
    (0, 1, 0, True),
    (0, 0, 1, True),
    (2, 0, 0, False),
    (0, 2, 0, False),
    (0, 0, 2, False),
    (1, 1, 0, False),
    (1, 0, 1, False),
    (0, 1, 1, False),
)


def splitmix64(seed: int, count: int) -> NDArray[np.float64]:
    """The first ``count`` draws of SplitMix64 from ``seed``, uniform in [0, 1).

    Draw k is a function of k alone (the state advances by a fixed increment), so
    the stream is computed at once; uint64 arithmetic wraps as in C++.
    """
    state = np.uint64(seed) + np.arange(1, count + 1, dtype=np.uint64) * _GOLDEN
    z = (state ^ (state >> np.uint64(30))) * _MIX_1
    z = (z ^ (z >> np.uint64(27))) * _MIX_2
    z ^= z >> np.uint64(31)
    return (z >> np.uint64(11)).astype(np.float64) * 2.0**-53


@dataclass(frozen=True, eq=False)
class Couplings:
    first: NDArray[np.int32]
    second: NDArray[np.int32]
    values: NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class NetworkData:
    """The network as arrays, before it goes into a model."""

    side: int
    space: int
    numbers: NDArray[np.int32]
    temperature: NDArray[np.float64]
    capacity: NDArray[np.float64]
    load: NDArray[np.float64]
    conductive: Couplings
    radiative: Couplings
    total_load: float

    @property
    def node_count(self) -> int:
        return int(self.numbers.size) + 1

    @property
    def coupling_count(self) -> int:
        return int(self.conductive.values.size + self.radiative.values.size)


def _frozen[T: np.generic](array: NDArray[T]) -> NDArray[T]:
    array.setflags(write=False)
    return array


@cache
def make_network(side: int) -> NetworkData:
    """The network of ``side``^3 nodes (made once per side: the arrays are read-only)."""
    count = side**3
    k = np.arange(count, dtype=np.int64)
    x, y, z = k % side, (k // side) % side, k // (side * side)
    # Per node: one slot per offset, then the coupling to space; row-major order
    # of the slots in use is the order of the draws.
    valid = np.zeros((count, len(_OFFSETS) + 1), dtype=np.bool_)
    other = np.full(valid.shape, count + 1, dtype=np.int64)
    for slot, (dx, dy, dz, _) in enumerate(_OFFSETS):
        valid[:, slot] = (x + dx < side) & (y + dy < side) & (z + dz < side)
        other[:, slot] = 1 + (x + dx) + side * ((y + dy) + side * (z + dz))
    last = side - 1
    valid[:, -1] = (x == 0) | (y == 0) | (z == 0) | (x == last) | (y == last) | (z == last)
    rows, slots = np.nonzero(valid)

    draws = splitmix64(0x5EED + side, 3 * count + rows.size)
    temperature = 270.0 + 20.0 * draws[0 : 3 * count : 3]
    capacity = np.where(k % 10 == 0, 0.0, 50.0 * np.exp(2.0 * draws[1 : 3 * count : 3]))
    load = np.where(k % 5 == 1, 0.25 + 0.5 * draws[2 : 3 * count : 3], 0.0)

    u = draws[3 * count :]
    scale = np.full(len(_OFFSETS) + 1, 2e-3)
    scale[-1] = 7.5e-5 * side
    values = np.where(slots < 3, 0.05 + 0.5 * u, scale[slots] * (0.5 + u))
    first = (rows + 1).astype(np.int32)
    second = other[rows, slots].astype(np.int32)
    conductive = slots < 3

    def couplings(mask: NDArray[np.bool_]) -> Couplings:
        return Couplings(
            _frozen(np.ascontiguousarray(first[mask])),
            _frozen(np.ascontiguousarray(second[mask])),
            _frozen(np.ascontiguousarray(values[mask])),
        )

    return NetworkData(
        side=side,
        space=count + 1,
        numbers=_frozen(np.arange(1, count + 1, dtype=np.int32)),
        temperature=_frozen(temperature),
        capacity=_frozen(capacity),
        load=_frozen(load),
        conductive=couplings(conductive),
        radiative=couplings(~conductive),
        total_load=float(load.sum()),
    )


@dataclass(frozen=True)
class _Items:
    """The network as Python lists, the way a script holds it before adding it item by item."""

    nodes: list[tuple[int, float, float, float]]
    conductive: list[tuple[int, int, float]]
    radiative: list[tuple[int, int, float]]

    @classmethod
    def of(cls, data: NetworkData) -> _Items:
        def rows(couplings: Couplings) -> list[tuple[int, int, float]]:
            return list(
                zip(
                    couplings.first.tolist(),
                    couplings.second.tolist(),
                    couplings.values.tolist(),
                    strict=True,
                )
            )

        nodes = list(
            zip(
                data.numbers.tolist(),
                data.temperature.tolist(),
                data.capacity.tolist(),
                data.load.tolist(),
                strict=True,
            )
        )
        return cls(nodes, rows(data.conductive), rows(data.radiative))


def build_by_item(space: int, items: _Items) -> pc.ThermalModel:
    """The network into a model one call per node and per coupling."""
    model = pc.ThermalModel("benchmark_network")
    tmm = model.tmm
    for number, temperature, capacity, load in items.nodes:
        node = Node(number)
        node.T = temperature
        node.C = capacity
        node.qi = load
        tmm.add_node(node)
    boundary = Node(space)
    boundary.type = NodeType.BOUNDARY
    boundary.T = SPACE_TEMPERATURE
    tmm.add_node(boundary)
    for first, second, value in items.conductive:
        tmm.add_conductive_coupling(first, second, value)
    for first, second, value in items.radiative:
        tmm.add_radiative_coupling(first, second, value)
    return model


def build_in_bulk(data: NetworkData) -> pc.ThermalModel:
    """The same network through the bulk calls."""
    model = pc.ThermalModel("benchmark_network")
    tmm = model.tmm
    tmm.add_nodes(data.numbers, T=data.temperature, C=data.capacity, qi=data.load)
    tmm.add_nodes(
        np.array([data.space], dtype=np.int32),
        NodeType.BOUNDARY,
        T=np.array([SPACE_TEMPERATURE]),
    )
    conductive, radiative = data.conductive, data.radiative
    tmm.add_conductive_couplings(conductive.first, conductive.second, conductive.values)
    tmm.add_radiative_couplings(radiative.first, radiative.second, radiative.values)
    return model


def _temperatures(model: pc.ThermalModel, numbers: NDArray[np.int32]) -> NDArray[np.float64]:
    return model.tmm.nodes.get_values(NodeAttribute.T, numbers)


def _check_temperatures(temperature: NDArray[np.float64], data: NetworkData) -> None:
    bad = ~(np.isfinite(temperature) & (temperature >= SPACE_TEMPERATURE) & (temperature <= 2000.0))
    if bad.any():
        first = int(np.flatnonzero(bad)[0])
        msg = f"node {int(data.numbers[first])} ends at {float(temperature[first])} K"
        raise CheckFailedError(msg)


def _check_balance(model: pc.ThermalModel, data: NetworkData) -> None:
    """Power radiated to space against the dissipated power, at steady state."""
    to_space = data.radiative.second == data.space
    temperature = _temperatures(model, np.ascontiguousarray(data.radiative.first[to_space]))
    radiated = float(
        np.sum(
            data.radiative.values[to_space]
            * STEFAN_BOLTZMANN
            * (temperature**4 - SPACE_TEMPERATURE**4)
        )
    )
    if abs(radiated - data.total_load) > LOAD_FRACTION_CHECK * data.total_load:
        msg = f"steady state radiates {radiated} W for {data.total_load} W dissipated"
        raise CheckFailedError(msg)


def _measure_build(data: NetworkData, build: Callable[[], pc.ThermalModel]) -> Measurement:
    start = time.perf_counter()
    model = build()
    seconds = time.perf_counter() - start
    nodes = model.tmm.nodes.num_nodes
    if nodes != data.node_count:
        msg = f"the model holds {nodes} nodes"
        raise CheckFailedError(msg)
    return Measurement(seconds, float(data.coupling_count), float(data.node_count))


def run_network_build(sizes: Sizes) -> Measurement:
    data = make_network(sizes.lattice_side)
    items = _Items.of(data)
    return _measure_build(data, lambda: build_by_item(data.space, items))


def run_network_build_bulk(sizes: Sizes) -> Measurement:
    data = make_network(sizes.lattice_side)
    return _measure_build(data, lambda: build_in_bulk(data))


def run_network_steady(sizes: Sizes) -> Measurement:
    data = make_network(sizes.lattice_side)
    model = build_in_bulk(data)
    solver = model.solvers.steady.steady_state
    start = time.perf_counter()
    solver.initialize()
    solver.solve()
    seconds = time.perf_counter() - start
    temperature = _temperatures(model, data.numbers)
    _check_temperatures(temperature, data)
    _check_balance(model, data)
    return Measurement(seconds, float(temperature.mean()), float(data.node_count))


def run_network_transient(sizes: Sizes) -> Measurement:
    data = make_network(sizes.lattice_side)
    model = build_in_bulk(data)
    solver = model.solvers.transient.crank_nicolson
    end_time = TIME_STEP * sizes.transient_steps
    solver.set_simulation_time(0.0, end_time, TIME_STEP, TIME_STEP * STEPS_PER_OUTPUT)
    start = time.perf_counter()
    solver.initialize()
    solver.solve()
    seconds = time.perf_counter() - start
    temperature = _temperatures(model, data.numbers)
    _check_temperatures(temperature, data)
    return Measurement(seconds, float(temperature.mean()), float(data.node_count))


# ---------------------------------------------------------------------------- scene and orbit
#
# The spacecraft is a unit box open at the top (floor and four walls, white paint)
# holding parallel fins (aluminised, mostly specular), every plate meshed d x d
# with both sides active. The open top lets rays escape, the fins shadow and
# reflect each other. The orbit puts the box on a circular orbit around a planet
# of radius 50 m at 55 m (as in the C++ suite) with the Sun 20 degrees above the
# orbit plane; the box keeps its axes fixed among the stars, as the C++ suite's
# box does while its planet moves around it.

SOLAR_CONSTANT = 1361.0  # [W/m^2]
PLANET_RADIUS = 50.0  # [m]
ORBIT_RADIUS = 55.0  # [m]
SUN_ELEVATION = 20.0  # [deg]
PLANET_GRAVITY = 9.81  # [m/s^2] at the surface; only sets the period
PLANET_TEMPERATURE = 255.0  # [K]
PLANET_ALBEDO = 0.3
MAP_RESOLUTION = 64  # direction maps of the planet loads: 64 x 64 cells
DENSE_FACES = 4096  # larger scenes go Tiled
TILE_BYTES = 256.0 * 1024.0 * 1024.0
CLOSURE_TOLERANCE = 1e-9
SEED = 2026

type _Point = tuple[float, float, float]


def _cuts(divisions: int) -> list[float]:
    return [i / divisions for i in range(divisions + 1)]


def _plates(fins: int) -> list[tuple[str, tuple[_Point, _Point, _Point], bool]]:
    """(name, the three corners of the rectangle, whether it is a fin) of every plate."""
    plates: list[tuple[str, tuple[_Point, _Point, _Point], bool]] = [
        ("floor", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), False),
        ("wall_x0", ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), False),
        ("wall_x1", ((1.0, 0.0, 0.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0)), False),
        ("wall_y0", ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)), False),
        ("wall_y1", ((0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 1.0)), False),
    ]
    for fin in range(fins):
        y = (fin + 1) / (fins + 1)
        plates.append((f"fin_{fin}", ((0.1, y, 0.1), (0.9, y, 0.1), (0.1, y, 0.9)), True))
    return plates


def make_spacecraft(sizes: Sizes, *, nodes: bool = False) -> gmm.GeometryModel:
    """The open box and its fins; with ``nodes`` each plate side is one thermal node."""
    model = gmm.GeometryModel("benchmark_spacecraft")
    # (IR emissivity, IR specular reflectivity, IR transmissivity, solar absorptivity,
    # solar specular reflectivity, solar transmissivity)
    paint = gmm.OpticalMaterial("white_paint", [0.85, 0.0, 0.0, 0.25, 0.0, 0.0])
    foil = gmm.OpticalMaterial("aluminised_foil", [0.1, 0.8, 0.0, 0.15, 0.8, 0.0])
    cuts = _cuts(sizes.mesh_divisions)
    for index, (name, corners, fin) in enumerate(_plates(sizes.fins)):
        mesh = gmm.ThermalMesh(cuts, cuts)
        material = foil if fin else paint
        mesh.side1_optical = material
        mesh.side2_optical = material
        if nodes:
            mesh.node1_start = 10 * (index + 1) + 1
            mesh.node2_start = 10 * (index + 1) + 2
            mesh.node1_step = 0
            mesh.node2_step = 0
        model.add(gmm.GeometryItem(name, gmm.Rectangle(*corners), mesh))
    return model


def accum_config(faces: int) -> rad.AccumConfig:
    """Dense up to a few thousand faces, Tiled in blocks of about 256 MiB above."""
    config = rad.AccumConfig()
    if faces <= DENSE_FACES:
        return config
    row_bytes = 8.0 * (faces + rad.num_virtual_columns)
    rows = min(max(math.floor(TILE_BYTES / row_bytes), 1), faces)
    config.layout = rad.AccumLayout.Tiled
    config.tile_rows = rows
    return config


def trace_settings(rays: int) -> rad.TraceSettings:
    settings = rad.TraceSettings()
    settings.rays_per_face = rays
    settings.seed = SEED
    return settings


def sun_direction() -> NDArray[np.float64]:
    """Sun -> spacecraft, for the Sun at SUN_ELEVATION above the x-y plane."""
    elevation = math.radians(SUN_ELEVATION)
    return np.array([-math.cos(elevation), 0.0, -math.sin(elevation)])


def make_scene(device: rad.Device, model: gmm.GeometryModel) -> rad.RadiativeScene:
    return rad.RadiativeScene(device, model.mesh_parts(), model.material_table())


def run_scene_build(sizes: Sizes) -> Measurement:
    device = rad.Device.create()
    start = time.perf_counter()
    model = make_spacecraft(sizes)
    scene = make_scene(device, model)
    seconds = time.perf_counter() - start
    return Measurement(seconds, float(model.mesh.nf()), float(scene.num_faces()))


def run_scene_vf(sizes: Sizes) -> Measurement:
    device = rad.Device.create()
    scene = make_scene(device, make_spacecraft(sizes))
    accumulator = rad.VfAccumulator(scene, accum_config(scene.num_faces()))
    start = time.perf_counter()
    scene.accumulate_vf(accumulator, trace_settings(sizes.rays_per_face))
    result = accumulator.result()
    seconds = time.perf_counter() - start
    row_sums = np.asarray(result.row_sums)
    error = np.abs(row_sums - 1.0)
    if np.any(error > CLOSURE_TOLERANCE):
        row = int(np.argmax(error))
        msg = f"view factors of face {row} sum to {float(row_sums[row])}"
        raise CheckFailedError(msg)
    return Measurement(seconds, float(result.vf.sum()), float(scene.num_faces()))


def run_scene_exchange(sizes: Sizes) -> Measurement:
    device = rad.Device.create()
    scene = make_scene(device, make_spacecraft(sizes))
    accumulator = rad.ExchangeAccumulator(scene, rad.Band.IR, accum_config(scene.num_faces()))
    start = time.perf_counter()
    scene.accumulate_exchange(accumulator, trace_settings(sizes.rays_per_face))
    result = accumulator.result()
    seconds = time.perf_counter() - start
    total = float(result.factors.sum())
    if not (math.isfinite(total) and total > 0.0):
        msg = f"exchange factors sum to {total}"
        raise CheckFailedError(msg)
    return Measurement(seconds, total, float(scene.num_faces()))


def run_scene_solar(sizes: Sizes) -> Measurement:
    device = rad.Device.create()
    scene = make_scene(device, make_spacecraft(sizes))
    accumulator = rad.SolarAccumulator(scene)
    sun = rad.SolarState(sun_direction(), SOLAR_CONSTANT)
    start = time.perf_counter()
    scene.accumulate_solar(sun, accumulator, trace_settings(sizes.rays_per_face))
    result = accumulator.result()
    seconds = time.perf_counter() - start
    total = float(np.sum(result.total))
    # The box intercepts less than its largest projected area, sqrt(3) m^2.
    if not (0.0 < total < math.sqrt(3.0) * SOLAR_CONSTANT):
        msg = f"the box absorbs {total} W"
        raise CheckFailedError(msg)
    return Measurement(seconds, total, float(scene.num_faces()))


def orbit_missing() -> str | None:
    """Why the orbit case cannot run on this installation, or None."""
    try:
        importlib.import_module("pycanha.orbit")
    except ImportError:
        return "pycanha.orbit not available"
    if not hasattr(rad, "EscapeTallyConfig"):
        return "pycanha-core has no escape-direction tally (EscapeTallyConfig)"
    return None


def _check_orbit(solar: NDArray[np.float64], infrared: NDArray[np.float64]) -> None:
    """Position 0 is between the planet and the Sun, the opposite one in its shadow."""
    if not solar[0] > 0.0:
        msg = "no sunlight at the sunward position"
        raise CheckFailedError(msg)
    if solar.size % 2 == 0 and solar[solar.size // 2] != 0.0:
        msg = f"sunlight in the planet's shadow: {float(solar[solar.size // 2])} W"
        raise CheckFailedError(msg)
    if not np.all(infrared > 0.0):
        msg = "a position does not see the planet"
        raise CheckFailedError(msg)


def run_orbit_loads(sizes: Sizes) -> Measurement:
    orb: Any = importlib.import_module("pycanha.orbit")
    device = rad.Device.create()
    model = make_spacecraft(sizes, nodes=True)
    scene = make_scene(device, model)
    face_nodes = np.asarray(model.mesh.node_numbers)
    settings = trace_settings(sizes.orbit_rays_per_face)
    positions = max(1, sizes.orbit_positions)
    anomalies = 360.0 * np.arange(positions) / positions
    start = time.perf_counter()
    mission = orb.Mission(
        planet=orb.Planet(
            radius=PLANET_RADIUS,
            mu=PLANET_GRAVITY * PLANET_RADIUS**2,
            albedo=PLANET_ALBEDO,
            ir_temperature=PLANET_TEMPERATURE,
        ),
        sun=orb.Sun(declination=SUN_ELEVATION, constant=SOLAR_CONSTANT, infinitely_far=True),
        orbit=orb.Keplerian(perigee_altitude=ORBIT_RADIUS - PLANET_RADIUS),
        attitude=orb.Pointing(primary=("+Z", (0.0, 0.0, 1.0)), secondary=("+X", (1.0, 0.0, 0.0))),
        eclipse=orb.EclipseModel.CYLINDRICAL,
    )
    timeline = mission.timeline(anomalies=anomalies)
    tracer = orb.SceneTracer(scene=scene, settings=settings, face_nodes=face_nodes)
    maps = orb.SceneMapProvider(
        scene=scene, settings=settings, face_nodes=face_nodes, resolution=MAP_RESOLUTION
    ).direction_maps()
    loads = orb.orbital_loads(timeline, maps, sunlight=orb.Sunlight(tracer))
    seconds = time.perf_counter() - start
    solar = np.asarray(loads.solar.total(), dtype=np.float64)
    _check_orbit(solar, np.asarray(loads.infrared.total(), dtype=np.float64))
    return Measurement(seconds, float(solar.mean()), float(positions))


CASES: tuple[Case, ...] = (
    Case(
        "network.build",
        "add the nodes and couplings one call at a time",
        "nodes",
        "couplings",
        run_network_build,
    ),
    Case(
        "network.build_bulk",
        "add the nodes and couplings with the bulk calls",
        "nodes",
        "couplings",
        run_network_build_bulk,
    ),
    Case(
        "network.steady",
        "steady state with radiation, default settings",
        "nodes",
        "mean T [K]",
        run_network_steady,
    ),
    Case(
        "network.transient",
        "Crank-Nicolson transient, default settings",
        "nodes",
        "mean T [K]",
        run_network_transient,
    ),
    Case(
        "scene.build",
        "mesh the spacecraft and build the radiative scene",
        "faces",
        "faces",
        run_scene_build,
        needs_gpu=True,
    ),
    Case(
        "scene.vf",
        "view factors of every face",
        "faces",
        "sum of view factors",
        run_scene_vf,
        needs_gpu=True,
    ),
    Case(
        "scene.exchange_ir",
        "infrared exchange factors, every bounce",
        "faces",
        "sum of exchange factors [m^2]",
        run_scene_exchange,
        needs_gpu=True,
    ),
    Case(
        "scene.solar",
        "absorbed sunlight, direct and reflected",
        "faces",
        "absorbed [W]",
        run_scene_solar,
        needs_gpu=True,
    ),
    Case(
        "orbit.loads",
        "pycanha.orbit over the positions: Sun, eclipse, sunlight, planet IR and albedo",
        "positions",
        "mean absorbed sunlight [W]",
        run_orbit_loads,
        needs_gpu=True,
        missing=orbit_missing,
    ),
)


# ---------------------------------------------------------------------------- running and reporting


def select(filters: Sequence[str]) -> list[Case]:
    """The cases whose name contains one of ``filters`` (every case without filters)."""
    if not filters:
        return list(CASES)
    return [case for case in CASES if any(text in case.name for text in filters)]


def device_name() -> str:
    """The name of the ray-tracing device, or "none"."""
    if not rad.is_available():
        return "none"
    try:
        return str(rad.Device.create().info.name)
    except RuntimeError:
        return "none"


def run_case(case: Case, sizes: Sizes, repeat: int, *, gpu: bool) -> CaseReport:
    report = CaseReport(case)
    reason = case.missing() if case.missing is not None else None
    if reason is None and case.needs_gpu and not gpu:
        reason = "no ray-tracing device"
    if reason is not None:
        report.status, report.note = "skipped", reason
        return report
    for run in range(repeat):
        try:
            measurement = case.run(sizes)
        except CheckFailedError as failure:
            report.status, report.note = "failed", str(failure)
            break
        except Exception as error:  # a broken case is reported, the others still run
            report.status, report.note = "failed", f"error: {error}"
            break
        report.runs.append(measurement)
        print(f"{case.name} run {run + 1}: {measurement.seconds:g} s", file=sys.stderr)
    return report


def pycanha_version() -> str:
    """The version of the pycanha that was imported.

    Its installed metadata when the import came from that installation; otherwise
    (a source tree on the path, an editable install) the tree's pyproject.toml, since
    the metadata found may belong to another copy.
    """
    module = Path(pc.__file__).resolve()
    try:
        installed = distribution("pycanha")
    except PackageNotFoundError:
        installed = None
    if installed is not None:
        location = Path(str(installed.locate_file("pycanha/__init__.py"))).resolve()
        if location == module:
            return installed.version
    pyproject = module.parents[2] / "pyproject.toml"
    if pyproject.is_file():
        project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {})
        if project.get("name") == "pycanha" and "version" in project:
            return str(project["version"])
    return str(pc.__version__)


def pycanha_core_version() -> str:
    """The version of the compiled pycanha-core that was imported."""
    core = importlib.import_module("pycanha_core")
    try:
        return str(core.__version__)
    except AttributeError:
        return version("pycanha-core")


def _os_name() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("linux"):
        return "linux"
    return "unknown"


def _number(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _case_json(report: CaseReport) -> dict[str, Any]:
    case = report.case
    return {
        "name": case.name,
        "status": report.status,
        "size": _number(report.runs[0].size if report.runs else 0.0),
        "size_unit": case.size_unit,
        "min": _number(report.min_seconds()),
        "median": _number(report.median_seconds()),
        "times": [_number(run.seconds) for run in report.runs],
        "result": _number(report.runs[-1].result if report.runs else 0.0),
        "result_name": case.result_name,
        "note": report.note,
    }


def make_sizes(size: str = "medium", nodes: int = 0, faces: int = 0) -> Sizes:
    sizes = preset(size)
    if sizes is None:
        msg = f"unknown size '{size}'"
        raise ValueError(msg)
    scale_to(sizes, nodes, faces)
    return sizes


def run_benchmarks(
    size: str = "medium",
    *,
    nodes: int = 0,
    faces: int = 0,
    cases: Sequence[str] = (),
    repeat: int | None = None,
    label: str = "",
) -> dict[str, Any]:
    """Run the selected cases and return the report (schema "pycanha-benchmarks/1").

    ``cases`` selects the cases whose name contains one of the texts (all when
    empty); ``repeat`` defaults to 1 at the smoke size and 3 otherwise. A case
    that fails its check is reported as failed; the others still run.
    """
    sizes = make_sizes(size, nodes, faces)
    if repeat is None:
        repeat = 1 if sizes.name == "smoke" else 3
    if repeat < 1:
        msg = "repeat must be at least 1"
        raise ValueError(msg)
    device = device_name()
    reports = [run_case(case, sizes, repeat, gpu=device != "none") for case in select(cases)]
    versions = {"pycanha": pycanha_version(), "pycanha_core": pycanha_core_version()}
    return {
        "schema": SCHEMA,
        "suite": "pycanha",
        "version": versions["pycanha"],
        "versions": versions,
        # The core's build type is not exposed to Python; "versions" names both packages.
        "build_type": "",
        "label": label,
        "machine": {"os": _os_name(), "cpu_threads": os.cpu_count() or 0, "device": device},
        "repeat": repeat,
        "sizes": asdict(sizes),
        "cases": [_case_json(report) for report in reports],
    }


def format_table(report: dict[str, Any]) -> str:
    """A plain-text table of the report's cases for the console."""
    lines = [f"{'case':<22}{'size':>10}{'min [s]':>12}{'median [s]':>12}  result"]
    for case in report["cases"]:
        if case["status"] != "ok":
            lines.append(f"{case['name']:<22}  {case['status']}: {case['note']}")
            continue
        lines.append(
            f"{case['name']:<22}{case['size']:>10g}{case['min']:>12.4f}{case['median']:>12.4f}"
            f"  {case['result']:.6g} ({case['result_name']})"
        )
    return "\n".join(lines)


def _whole(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        msg = f"needs a whole number, not '{text}'"
        raise argparse.ArgumentTypeError(msg)
    return value


def parse(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Synthetic speed benchmarks of pycanha (see benchmarks/README.md).",
    )
    parser.add_argument("--size", default="medium", choices=["smoke", "small", "medium", "large"])
    parser.add_argument("--nodes", type=_whole, default=0, help="network of about N nodes")
    parser.add_argument("--faces", type=_whole, default=0, help="scene of about N faces")
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        metavar="TEXT",
        help="only the cases whose name contains TEXT (several --case, or TEXT,TEXT: the union)",
    )
    parser.add_argument("--repeat", type=_whole, default=None, help="runs per case (3; smoke 1)")
    parser.add_argument("--json", default="", metavar="FILE", help="write the report to FILE")
    parser.add_argument("--label", default="", help="a label for the report")
    parser.add_argument("--list", action="store_true", help="list the cases and stop")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="--size smoke --repeat 1: every case once, at a tiny size, with its checks",
    )
    args = parser.parse_args(argv)
    if args.smoke:
        args.size = "smoke"
        if args.repeat is None:
            args.repeat = 1
    if args.repeat is not None and args.repeat < 1:
        parser.error("--repeat must be at least 1")
    args.case = [part for text in args.case for part in text.split(",") if part]
    return args


def main(argv: Sequence[str]) -> int:
    args = parse(argv)
    if args.list:
        for case in select(args.case):
            print(f"{case.name}{'  [gpu]  ' if case.needs_gpu else '  '}{case.description}")
        return 0
    # A benchmark leaves nothing behind: pycanha's log records still reach the console.
    pc.log.set_file_output(False)
    report = run_benchmarks(
        args.size,
        nodes=args.nodes,
        faces=args.faces,
        cases=args.case,
        repeat=args.repeat,
        label=args.label,
    )
    print(format_table(report))
    if args.json:
        try:
            Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        except OSError as error:
            print(f"could not write {args.json}: {error}", file=sys.stderr)
            return 1
    return 1 if any(case["status"] == "failed" for case in report["cases"]) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
