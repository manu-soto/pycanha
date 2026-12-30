"""The library of materials: its values, their sources and the materials made from it."""

from __future__ import annotations

import numpy as np
import pytest

import pycanha as pc
from pycanha import gmm, materials
from pycanha.materials import BULKS, FINISHES, Curve

CURVES = [
    pytest.param(curve, id=f"{bulk.name}-{kind}")
    for bulk in BULKS.values()
    for kind, curve in (("k", bulk.conductivity), ("cp", bulk.specific_heat))
    if isinstance(curve, Curve)
]


@pytest.mark.parametrize("bulk", BULKS.values(), ids=lambda bulk: bulk.name)
def test_every_bulk_value_has_a_source_and_a_plausible_size(bulk: materials.Bulk) -> None:
    for value in (bulk.density, bulk.conductivity, bulk.specific_heat):
        if value is not None:
            assert value.source.url.startswith("https://")
            assert value.source.rights
            assert value.where
    assert 0.1 < bulk.conductivity(300.0) < 420.0
    assert 380.0 < bulk.specific_heat(300.0) < 1100.0
    assert bulk.density is None or 1000.0 < bulk.density(300.0) < 9000.0


@pytest.mark.parametrize("finish", FINISHES.values(), ids=lambda finish: finish.name)
def test_every_finish_has_a_source_and_properties_of_a_surface(finish: materials.Finish) -> None:
    entries = [finish, *finish.exposures.values()]
    for entry in entries:
        assert entry.source.url.startswith("https://")
        assert entry.source.rights
        assert entry.where
    assert 0.0 < finish.absorptivity_solar < 1.0
    assert (finish.emissivity_ir is None) == (not finish.emittance)
    for exposure in finish.exposures.values():
        for value in (*exposure.absorptivity_solar, *(exposure.emissivity_ir or ())):
            assert 0.0 < value < 1.0


def test_the_equations_of_the_steels_give_the_tables_of_their_source() -> None:
    # ANL-75-55, tables 10 (W/(cm K)) and 2 (cal/(g K)), at 400 and 1000 K. The
    # equations are within one unit of the last digit of the tables.
    printed = {
        "steel_304l": ((0.1459, 0.2429), (0.1251, 0.1444)),
        "steel_316l": ((0.1553, 0.2496), (0.1224, 0.1414)),
    }
    for name, (conductivity, specific_heat) in printed.items():
        steel = BULKS[name]
        for i, temperature in enumerate((400.0, 1000.0)):
            k, cp = steel.conductivity(temperature), steel.specific_heat(temperature)
            assert k == pytest.approx(100.0 * conductivity[i], abs=0.0101)
            assert cp == pytest.approx(4184.0 * specific_heat[i], abs=0.4185)


#: Density [kg/m3], conductivity [W/(m K)] and specific heat [J/(kg K)], these two at
#: 100 K and 300 K, worked out from the sources apart from the library.
WORKED_OUT = {
    "aluminium_2014_t6": (2800.0, (154.8, 154.8), (962.3, 962.3)),
    "aluminium_6061_t6": (2700.0, (97.70, 155.3), (492.2, 953.9)),
    "aluminium_7075_t6": (2800.0, (129.7, 129.7), (962.3, 962.3)),
    "copper_ofhc": (8890.0, (461.5, 396.3), (255.3, 389.4)),
    "g10_cr_normal": (None, (0.3096, 0.6080), (316.9, 998.7)),
    "g10_cr_warp": (None, (0.4477, 0.8636), (316.9, 998.7)),
    "inconel_718": (8190.0, (7.119, 9.793), (435.1, 435.1)),
    "kapton": (1427.3, (0.1419, 0.1919), (413.7, 754.5)),
    "ptfe": (2150.3, (0.2434, 0.2728), (384.6, 1032.0)),
    "steel_301": (7910.0, (16.32, 16.32), (502.1, 502.1)),
    "steel_304": (7894.0, (9.224, 15.31), (275.5, 469.4)),
    "steel_304l": (7894.0, (None, 12.97), (None, 509.9)),
    "steel_316": (7954.0, (9.224, 15.31), (273.0, 490.2)),
    "steel_316l": (7954.0, (None, 13.96), (None, 498.8)),
    "titanium_6al_4v": (4424.0, (3.804, 7.555), (564.8, 564.8)),
}


@pytest.mark.parametrize("bulk", BULKS.values(), ids=lambda bulk: bulk.name)
def test_a_bulk_has_the_values_worked_out_from_its_sources(bulk: materials.Bulk) -> None:
    density, conductivity, specific_heat = WORKED_OUT[bulk.name]
    assert (bulk.density and bulk.density(300.0)) == pytest.approx(density)
    for values, printed in (
        (bulk.conductivity, conductivity),
        (bulk.specific_heat, specific_heat),
    ):
        for temperature, value in zip((100.0, 300.0), printed, strict=True):
            if value is not None:
                assert values(temperature) == pytest.approx(value, rel=6e-4)


def test_the_curves_agree_with_other_sources() -> None:
    # The NASA handbook of the 6061 alloy: 0.40 cal/(cm s K) at 25 degC.
    assert BULKS["aluminium_6061_t6"].conductivity(298.15) == pytest.approx(167.4, rel=0.08)
    # The steels of NIST below 300 K and those of Argonne above.
    for below, above in (("steel_304", "steel_304l"), ("steel_316", "steel_316l")):
        cold, hot = BULKS[below], BULKS[above]
        assert cold.conductivity(300.0) == pytest.approx(hot.conductivity(300.0), rel=0.2)
        assert cold.specific_heat(300.0) == pytest.approx(hot.specific_heat(300.0), rel=0.1)


@pytest.mark.parametrize("curve", CURVES)
def test_a_table_follows_its_curve(curve: Curve) -> None:
    table = curve.table()
    assert (table.x[0], table.x[-1]) == (curve.lowest, curve.highest)
    middle = np.sqrt(table.x[1:] * table.x[:-1])
    expected = [curve(float(t)) for t in middle]
    assert np.interp(middle, table.x, table.y) == pytest.approx(expected, rel=1e-3)


def test_there_is_no_value_outside_the_range_of_a_curve() -> None:
    with pytest.raises(ValueError, match=r"350\.0 K is outside the 4-300 K of 304 stainless"):
        BULKS["steel_304"].material(350.0)


def test_a_bulk_becomes_a_material_in_si() -> None:
    alloy = BULKS["aluminium_7075_t6"].material()
    assert alloy.name == "aluminium_7075_t6"
    assert alloy.density == pytest.approx(2800.0)
    assert alloy.conductivity == pytest.approx(0.31 * 418.4)
    assert alloy.specific_heat == pytest.approx(0.23 * 4184.0)


def test_a_density_that_no_source_gives_is_asked_for() -> None:
    with pytest.raises(ValueError, match="no density for g10_cr_warp"):
        BULKS["g10_cr_warp"].material()
    assert BULKS["g10_cr_warp"].material(density=1850.0).density == 1850.0


def test_the_conduction_of_a_model_follows_the_curves() -> None:
    model = pc.ThermalModel("bar")
    titanium = BULKS["titanium_6al_4v"].material(parameters=model.parameters)
    assert titanium.conductivity_table == "k_titanium_6al_4v"
    assert titanium.specific_heat_table == ""  # a single value
    # Asked for again, the table is the same one.
    BULKS["titanium_6al_4v"].material(parameters=model.parameters)
    assert model.parameters.table_names() == ["k_titanium_6al_4v"]

    mesh = gmm.ThermalMesh([0.0, 0.5, 1.0], [0.0, 1.0])
    mesh.node1_start = mesh.node2_start = 1
    mesh.node1_step = mesh.node2_step = 1
    mesh.side1_material = mesh.side2_material = titanium
    mesh.side1_thick = mesh.side2_thick = 0.001
    bar = gmm.Rectangle((0, 0, 0), (0.2, 0, 0), (0, 0.1, 0))
    model.gmm.add(gmm.GeometryItem("bar", bar, mesh))
    options = pc.conduction.TmmBuildOptions()
    options.initial_temperature = 100.0
    model.build_tmm_from_gmm(options)
    # Two sheets of 1 mm by 0.1 m, over 0.1 m.
    conductance = model.tmm.conductive_couplings.get_coupling_value(1, 2)
    assert conductance == pytest.approx(
        0.002 * BULKS["titanium_6al_4v"].conductivity(100.0), rel=1e-3
    )


def test_a_specific_heat_with_a_curve_has_its_table() -> None:
    parameters = pc.parameters.Parameters()
    ptfe = BULKS["ptfe"].material(parameters=parameters)
    assert (ptfe.conductivity_table, ptfe.specific_heat_table) == ("k_ptfe", "cp_ptfe")
    table = parameters.table("cp_ptfe")
    assert table.evaluate(100.0) == pytest.approx(BULKS["ptfe"].specific_heat(100.0), rel=1e-3)


def test_a_table_of_the_user_is_not_replaced() -> None:
    parameters = pc.parameters.Parameters()
    parameters.add_table("cp_ptfe", pc.tmm.LookupTable1D(np.array([1.0, 2.0]), np.ones(2)))
    with pytest.raises(ValueError, match="another table cp_ptfe"):
        BULKS["ptfe"].material(parameters=parameters)
    assert parameters.table_names() == ["cp_ptfe"]  # nothing half added


def test_a_finish_becomes_a_material_new_and_after_an_exposure() -> None:
    paint = FINISHES["s13gp_lo1"]
    new, dark = paint.material(), paint.material("leo_wake")
    assert (new.name, new.absorptivity_solar, new.emissivity_ir) == ("s13gp_lo1", 0.18, 0.90)
    assert (dark.name, dark.absorptivity_solar) == ("s13gp_lo1_leo_wake", 0.34)


def test_absorptance_and_emittance_are_not_mixed_up() -> None:
    # One of each kind of surface: absorptance, emittance.
    printed = {
        ("gold_electroplated", None): (0.23, 0.03),
        ("black_chrome", None): (0.96, 0.62),
        ("z93p", None): (0.14, 0.91),
        ("a276", "uv_1036_esh"): (0.44, 0.88),
        ("teflon_silver_51um", "leo_ram"): (0.07, 0.59),
        ("z93c55", "geo_15_years"): (0.45, 0.94),
        ("beta_cloth_aluminized", "leo_wake"): (0.38, 0.89),
    }
    for (name, exposure), values in printed.items():
        material = FINISHES[name].material(exposure)
        assert (material.absorptivity_solar, material.emissivity_ir) == values


def test_the_exposures_in_geostationary_orbit_say_how_clean_they_were() -> None:
    reflector = FINISHES["osr"].exposures
    assert reflector["geo_10_years"].absorptivity_solar == (0.08, 0.10)
    assert "clean" in reflector["geo_10_years"].conditions
    assert reflector["geo_337_days_contaminated"].absorptivity_solar == (0.15, 0.26)
    assert "contamination" in reflector["geo_337_days_contaminated"].conditions


def test_an_emittance_not_measured_after_the_exposure_stays() -> None:
    teflon = FINISHES["teflon_silver_127um"]
    assert teflon.exposures["geo_10_years"].emissivity_ir is None
    old = teflon.material("geo_10_years")
    assert (old.absorptivity_solar, old.emissivity_ir) == (0.34, teflon.emissivity_ir)


def test_an_emittance_that_no_source_gives_is_asked_for() -> None:
    with pytest.raises(ValueError, match="no emittance for osr"):
        FINISHES["osr"].material("geo_10_years")
    assert FINISHES["osr"].material("geo_10_years", emissivity_ir=0.8).emissivity_ir == 0.8


def test_an_unknown_name_says_what_there_is() -> None:
    with pytest.raises(KeyError, match="did you mean aluminium_6061_t6"):
        BULKS["aluminum_6061"]
    with pytest.raises(KeyError, match="no exposure 'geo', only: leo_ram, leo_wake"):
        FINISHES["z93p"].material("geo")
    with pytest.raises(KeyError, match="only: none"):
        FINISHES["z306"].material("geo")


def test_the_library_prints_its_values_with_their_sources() -> None:
    assert "2.7 g/cm3 at 20 degC [NASA CR-123772" in str(BULKS)
    text = str(FINISHES)
    assert "leo_wake: absorptance 0.18 -> 0.34, emittance 0.90 -> 0.90 after 3.95 years" in text
    assert "0.11 estimated after 15 years in geosynchronous orbit" in text
    assert "Hasegawa" in str(FINISHES["osr"].source)
