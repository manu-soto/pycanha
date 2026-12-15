"""Planet temperature and albedo given as latitude x longitude matrices."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from pycanha import orbit as orb
from pycanha.io.esatan.cases import read_esatan_erk

if TYPE_CHECKING:
    from pathlib import Path


def mission(tmp_path: Path, arguments: str, before: str = "") -> orb.Mission:
    path = tmp_path / "maps.erk"
    path.write_text(
        f"BEGIN_MODEL M\nRADIATIVE_CASE A;\n{before}"
        f"DEFINE_MISSION(radiative_case = A, {arguments});\nEND_MODEL\n",
        encoding="utf-8",
    )
    read = read_esatan_erk(path, on_diagnostic=lambda _: None)
    assert not read.diagnostics.items, [str(d) for d in read.diagnostics]
    spec = read.session.radiative_case("A").mission
    assert spec is not None
    built, _ = spec.to_mission()
    return built


def test_a_temperature_matrix_becomes_a_surface_map(tmp_path: Path) -> None:
    built = mission(
        tmp_path,
        'planet_temperature_method = "MATRIX", planet_temperature_distribution = t, '
        "planet_temperature_interpolate = TRUE, planet_temp_offset_lat = -10.0, "
        "planet_temp_offset_long = 5.0",
        before="REAL t[3, 4] = {200.0, 210.0, 220.0, 230.0, 240.0, 250.0, 260.0, 270.0, "
        "280.0, 290.0, 300.0, 310.0};\n",
    )
    surface = built.planet.ir_temperature
    assert isinstance(surface, orb.SurfaceMap)
    assert surface.values.shape == (3, 4)
    assert surface.values[1].tolist() == [240.0, 250.0, 260.0, 270.0]
    # the file's first row is the north end, as the orbit module's is: taken as written
    assert surface.values[0].tolist() == [200.0, 210.0, 220.0, 230.0]
    assert surface.values[2].tolist() == [280.0, 290.0, 300.0, 310.0]
    assert (surface.latitude_offset, surface.longitude_offset) == (-10.0, 5.0)
    assert surface.interpolate is True
    assert built.planet.albedo == 0.3


def test_a_constant_matrix_gives_the_uniform_planet_loads(tmp_path: Path) -> None:
    """A matrix holding one value everywhere is the uniform planet of that value."""
    values = ", ".join(["250.0"] * 12)
    common = (
        'orientation = "PLANET_ORIENTED", position_method = "ANGLE", angle_gap = 45.0, '
        "planet_albedo = 0.0"
    )
    mapped = mission(
        tmp_path,
        f'{common}, planet_temperature_method = "MATRIX", planet_temperature_distribution = t',
        before=f"REAL t[3, 4] = {{{values}}};\n",
    )
    uniform = mission(tmp_path, f"{common}, planet_temperature = 250.0")
    plates = [
        orb.Plate(node=1, normal=(0.0, 0.0, -1.0), area=1.0, absorptance_infrared=0.8),
        orb.Plate(node=2, normal=(1.0, 0.0, 0.0), area=1.0, absorptance_infrared=0.8),
    ]
    grid = orb.DirectionGrid.lat_long(n_longitude=72, n_latitude=36, samples=2)
    maps = orb.AnalyticMapProvider(grid=grid, elements=plates).direction_maps()
    anomalies = orb.grid(0.0, 360.0, step=45.0)
    loads = [
        orb.planet_loads(m.timeline(anomalies=anomalies), maps).infrared for m in (mapped, uniform)
    ]
    assert loads[0] is not None
    assert loads[1] is not None
    assert np.allclose(loads[0].values, loads[1].values, rtol=1e-12)


def test_an_albedo_matrix_without_its_table_cannot_be_built(tmp_path: Path) -> None:
    path = tmp_path / "maps.erk"
    path.write_text(
        "BEGIN_MODEL M\nRADIATIVE_CASE A;\n"
        'DEFINE_MISSION(radiative_case = A, planet_albedo_method = "MATRIX");\nEND_MODEL\n',
        encoding="utf-8",
    )
    spec = read_esatan_erk(path, on_diagnostic=lambda _: None).session.radiative_case("A").mission
    assert spec is not None
    with pytest.raises(ValueError, match="planet_albedo_distribution is not given"):
        spec.to_mission()
