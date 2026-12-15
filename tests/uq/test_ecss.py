"""The typical inaccuracies of ECSS-E-HB-31-03A and its equation 6-1."""

from __future__ import annotations

import numpy as np
import pytest

import pycanha as pc
from pycanha import uq
from pycanha.uq import ecss


def test_reachable_from_the_package() -> None:
    assert pc.uq is uq
    assert "uq" in pc.__all__
    assert uq.ecss is ecss


def test_table_6_2_as_printed() -> None:
    t = ecss.TABLE_6_2
    assert len(t) == 29  # the 28 printed rows and the very complex MLI of note [3]
    assert (t["solar_intensity"].plus, t["solar_intensity"].unit) == (21.0, "W/m2")
    assert t["earth_radiation"].plus == 65.0
    assert t["albedo_factor"].plus == 0.1
    assert (t["absorptivity"].plus, t["absorptivity_low"].plus) == (0.1, 0.03)
    assert (t["emissivity"].plus, t["emissivity_low"].plus) == (0.03, 0.02)
    assert not t["emissivity"].relative
    assert t["specularity_ratio"].plus == 0.5
    assert t["radiating_area"].plus == 0.05
    assert t["mli"].plus == 0.5
    assert (t["mli_very_complex"].plus, t["mli_very_complex"].minus) == (0.75, 0.5)
    assert (t["conductivity_homogeneous"].plus, t["conductivity_composite"].plus) == (0.1, 0.3)
    assert (t["contact_by_similarity"].plus, t["contact_tested"].plus) == (0.5, 0.25)
    assert (t["dissipation_small"].plus, t["dissipation_large"].plus) == (0.1, 0.05)
    assert (t["capacity_equipment"].plus, t["capacity_structure"].plus) == (0.25, 0.15)
    assert (t["view_factor_simple"].plus, t["view_factor_complex"].plus) == (0.1, 0.5)
    assert t["chamber_wall_temperature"].plus == 10.0
    assert t["chamber_wall_emittance"].plus == 0.03
    assert t["test_adaptor_temperature"].plus == 2.0
    assert t["test_adaptor_conductance"].plus == 0.5
    assert t["solar_simulation"].plus == 0.03
    assert t["test_configuration"].plus == 0.1
    assert (t["sensor_accuracy"].plus, t["sensor_position"].plus) == (1.5, 3.0)
    assert all(row.table == "6-2" for row in t.values())
    assert all(row.key == key for key, row in t.items())


def test_table_6_1_as_printed() -> None:
    t = ecss.TABLE_6_1
    assert len(t) == 8  # the 7 printed rows and the very complex MLI of note [1]
    assert t["mli"].plus == 0.5
    assert (t["mli_very_complex"].plus, t["mli_very_complex"].minus) == (1.0, 0.5)
    assert t["external_radiative_couplings"].plus == 0.2
    assert t["internal_radiative_couplings"].plus == 0.1
    assert t["linear_couplings"].plus == 0.5
    assert t["external_heat_loads"].plus == 0.2
    assert (t["internal_heat_loads_large"].plus, t["internal_heat_loads_small"].plus) == (0.2, 0.4)


def test_uncertain_builds_the_parameter() -> None:
    p = ecss.uncertain("eps_rad", "emissivity")
    assert (p.name, p.plus, p.below, p.relative) == ("eps_rad", 0.03, 0.03, False)
    assert (p.lower, p.upper) == (0.0, 1.0)
    assert p.sigma_level == 2.0
    assert "ECSS-E-HB-31-03A" in p.note
    assert "Table 6-2" in p.note
    q = ecss.uncertain("g", "contact_by_similarity", reciprocal=True, group="contacts")
    assert (q.relative, q.reciprocal, q.group) == (True, True, "contacts")
    r = ecss.uncertain("gl", "linear_couplings", table="6-1", nature="systematic")
    assert r.kind is uq.Nature.SYSTEMATIC
    assert "Table 6-1" in r.note
    with pytest.raises(KeyError, match="emissivity"):
        ecss.typical("emisivity")
    with pytest.raises(ValueError, match="6-3"):
        ecss.typical("emissivity", table="6-3")


def test_equation_6_1() -> None:
    assert ecss.combine([3.0, 4.0]) == pytest.approx(5.0)
    assert ecss.combine([3.0, 4.0], [1.0, 2.0]) == pytest.approx(8.0)
    stat = np.array([[3.0, 0.0], [4.0, 1.0]])
    syst = np.array([[0.5, 0.5]])
    np.testing.assert_allclose(ecss.combine(stat, syst), [5.5, 1.5])
    np.testing.assert_allclose(ecss.combine(np.zeros((0, 2)), syst), [0.5, 0.5])
