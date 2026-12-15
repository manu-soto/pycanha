# Benchmarks

Synthetic problems that time the parts of pycanha a thermal analysis spends its
time in, so that a change that slows them down is seen before it is merged. This
is the Python twin of pycanha-core's `benchmark/` suite: the same cases, sizes,
command line and report. It goes through pycanha's public API the way a user
script does, so it times pycanha's Python layer and the bindings on top of the
core. Everything is generated from fixed sequences: no model data is needed.

## The cases

| Case | What is timed | pycanha calls | Size |
|---|---|---|---|
| `network.build` | adding the nodes and couplings one call at a time | `ThermalModel`, `tmm.Node`, `tmm.add_node`, `add_conductive_coupling`, `add_radiative_coupling` | nodes |
| `network.build_bulk` | the same network through the bulk calls | `tmm.add_nodes`, `add_conductive_couplings`, `add_radiative_couplings` | nodes |
| `network.steady` | steady state with radiation, default solver settings | `model.solvers.steady.steady_state`: `initialize`, `solve` | nodes |
| `network.transient` | Crank-Nicolson transient, default solver settings | `model.solvers.transient.crank_nicolson` | nodes |
| `scene.build` | meshing the spacecraft and building the radiative scene | `gmm.GeometryModel`, `mesh_parts`, `material_table`, `radiative.RadiativeScene` | faces |
| `scene.vf` | view factors of every face | `radiative.VfAccumulator`, `accumulate_vf` | faces |
| `scene.exchange_ir` | infrared exchange factors, every bounce | `radiative.ExchangeAccumulator`, `accumulate_exchange` | faces |
| `scene.solar` | absorbed sunlight, direct and reflected | `radiative.SolarAccumulator`, `accumulate_solar` | faces |
| `orbit.loads` | the orbit pipeline: positions, attitude, Sun, eclipse, sunlight, planet infrared and albedo | `orbit.Mission.timeline`, `Sunlight`, `SceneTracer`, `SceneMapProvider`, `orbital_loads` | positions |

- **Network.** side³ nodes on a cubic lattice and one boundary node for deep
  space; conduction between neighbours, radiation inside the block and from the
  outer nodes to space. It is drawn from the same sequence (SplitMix64, seed
  `0x5EED + side`) in the same order as the C++ suite, so a size gives the same
  network in both and their steady-state mean temperatures compare.
- **Scene.** The same unit box open at the top (white paint) with parallel fins
  inside (aluminised, mostly specular), every plate meshed d × d with both sides
  active, traced with the same settings and seed as the C++ suite.
- **Orbit.** The same box, each plate side one node, on a circular orbit around a
  planet of radius 50 m at 55 m with the Sun 20° above the orbit plane; the box
  keeps its axes fixed among the stars, as in the C++ suite. Unlike the C++ case,
  which puts the planet in the scene and traces every position, `pycanha.orbit`
  computes the eclipse analytically, traces the sunlight once per Sun direction
  in the body frame (here one) and the planet's infrared and albedo once, as
  direction maps (64 × 64 cells); what grows with the positions is the time line
  and the planet loads. Its result, the mean absorbed sunlight, compares with the
  C++ one within the Monte Carlo noise. `pycanha.orbit` is not in every pycanha
  yet: without it, or without a core with the escape-direction tally, the case
  is skipped.

The radiative cases need a ray-tracing device (`pycanha.radiative.is_available()`)
and are skipped without one. Each case reports its time and one number of its
result (the sum of the view factors, the absorbed power, the mean temperature...)
with its consistency check: view-factor closure, steady-state energy balance,
sunlight at the first orbit position and none in the planet's shadow.

## Running

```
python benchmarks/run.py [--size smoke|small|medium|large] [--nodes N] [--faces N]
                         [--case TEXT]... [--repeat R] [--json FILE] [--label TEXT]
                         [--list] [--smoke]
```

or from Python, `run_benchmarks(size, nodes=..., faces=..., cases=..., repeat=...)`
in `run.py`, which returns the report. `tests/test_benchmarks.py` runs every case
once at the smoke size.

| Size | Nodes | Faces | Steps | Rays per face | Orbit positions |
|---|---|---|---|---|---|
| smoke | 65 | 48 | 5 | 200 | 2 |
| small | 1 001 | 1 024 | 50 | 500 | 4 |
| medium (default) | 8 001 | 10 000 | 100 | 1 000 | 12 |
| large | 64 001 | 50 176 | 100 | 1 000 | 24 |

`--nodes` and `--faces` set the network and the scene to about that size on top of
a preset. `--repeat` (3 by default, 1 at smoke) runs each case again from scratch;
the report keeps every time. The report (schema `pycanha-benchmarks/1`, suite
`pycanha`) gives the versions of pycanha and pycanha-core; its `build_type` is
empty, since the core's build type is not exposed to Python.

## Comparing two builds

```
python benchmarks/run.py --json base.json      # with the reference installation
python benchmarks/run.py --json head.json      # with the one under test
python benchmarks/compare.py base.json head.json
```

`compare.py` is the same file as pycanha-core's `benchmark/compare.py`. It judges
each case on the shortest time of each side and exits with 1 when one is more than
25 % slower (`--threshold`) or failed. Several reports per side
(`--base a1.json a2.json --head b1.json b2.json`), made in alternation on one
machine, damp the drift of a shared computer. Times only compare on one machine.
