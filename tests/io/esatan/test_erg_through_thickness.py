"""How an .erg shell's two sides are joined through its thickness.

Each plate is 0.4 x 0.3, two cells along its first edge (face pairs of 0.06),
2 mm of a bulk of conductivity K, side 1 numbered from p01 and side 2 from p11.
The conductance through a face pair is then K * 0.06 / 0.002 for BULK.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest

import pycanha as pc

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector

K = 120.0
PAIR = 0.4 / 2 * 0.3
BULK = K * PAIR / 0.002


def plate(p: int, extra: str = "") -> str:
    y = float(p)
    return (
        f"GEOMETRY T{p};\nT{p} = SHELL_RECTANGLE(point1 = [0.0, {y}, 0.0], "
        f"point2 = [0.4, {y}, 0.0], point4 = [0.0, {y + 0.3}, 0.0], nbase1 = {100 * p + 1}, "
        f"nbase2 = {100 * p + 11}, bulk = B, thick = 0.002, nodes1 = 2, nodes2 = 1{extra});\n"
    )


def build(tmp_path: Path, body: str, members: str) -> tuple[pc.ThermalModel, DiagnosticCollector]:
    path = tmp_path / "model.erg"
    path.write_text(
        f"BEGIN_MODEL M\nBULK B;\nB = [2700.0, 900.0, {K}];\n{body}M = {members};\nEND_MODEL\n",
        encoding="utf-8",
    )
    model = pc.ThermalModel("M")
    diagnostics = model.gmm.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)
    model.build_tmm_from_gmm()
    return model, diagnostics


def gl(model: pc.ThermalModel, a: int, b: int) -> float:
    try:
        return float(model.tmm.conductive_couplings.get_coupling_value(a, b))
    except (KeyError, IndexError, ValueError, RuntimeError):
        return 0.0


def gr(model: pc.ThermalModel, a: int, b: int) -> float:
    try:
        return float(model.tmm.radiative_couplings.get_coupling_value(a, b))
    except (KeyError, IndexError, ValueError, RuntimeError):
        return 0.0


def test_bulk_joins_the_half_slabs_whether_the_sides_conduct_or_only_radiate(
    tmp_path: Path,
) -> None:
    model, _ = build(
        tmp_path,
        plate(1)
        + plate(2, ', through_cond = "BULK"')
        + plate(3, ', side1 = "Radiative", side2 = "Radiative"')
        + plate(4, ', side1 = "Conductive", side2 = "Radiative"'),
        "T1 + T2 + T3 + T4",
    )
    for p in (1, 2, 3, 4):
        assert gl(model, 100 * p + 1, 100 * p + 11) == pytest.approx(BULK)
        assert gl(model, 100 * p + 2, 100 * p + 12) == pytest.approx(BULK)
    # Radiating sides still have no conductor in their plane.
    assert gl(model, 301, 302) == 0.0


def test_none_leaves_the_sides_unjoined(tmp_path: Path) -> None:
    model, _ = build(tmp_path, plate(1, ', through_cond = "NONE"'), "T1")
    assert gl(model, 101, 111) == 0.0
    assert gl(model, 102, 112) == 0.0
    # In its plane each side still conducts over its half of the thickness.
    assert gl(model, 101, 102) == pytest.approx(K * 0.001 * 0.3 / 0.2, rel=1e-3)


def test_effective_gives_a_conductor_and_a_radiative_conductor_per_face_pair(
    tmp_path: Path,
) -> None:
    model, _ = build(
        tmp_path,
        plate(1, ', through_cond = "EFFECTIVE", conductance = 5.0, emittance = 0.4')
        + plate(
            2,
            ', side1 = "Radiative", side2 = "Radiative", through_cond = "EFFECTIVE", '
            "conductance = 0.05, emittance = 0.03",
        )
        + plate(3, ', through_cond = "EFFECTIVE", emittance = 0.25')
        + plate(4, ', through_cond = "EFFECTIVE", conductance = 0.0, emittance = 0.0'),
        "T1 + T2 + T3 + T4",
    )
    assert gl(model, 101, 111) == pytest.approx(5.0 * PAIR)
    assert gr(model, 101, 111) == pytest.approx(0.4 * PAIR)
    assert gl(model, 202, 212) == pytest.approx(0.05 * PAIR)
    assert gr(model, 202, 212) == pytest.approx(0.03 * PAIR)
    assert gl(model, 301, 311) == 0.0
    assert gr(model, 301, 311) == pytest.approx(0.25 * PAIR)
    assert gl(model, 401, 411) == 0.0
    assert gr(model, 401, 411) == 0.0


def test_effective_uses_each_curved_face_pairs_exact_area(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "GEOMETRY C;\nC = SHELL_CYLINDER(point1 = [0.0, 0.0, 0.0], point2 = [0.0, 0.0, 0.3], "
        "point3 = [0.2, 0.0, 0.0], nbase1 = 1, nbase2 = 11, bulk = B, thick = 0.002, "
        'nodes1 = 4, nodes2 = 2, through_cond = "EFFECTIVE", conductance = 6.0);\n',
        "C",
    )
    pair = 2 * math.pi * 0.2 * 0.3 / 8
    for node in range(1, 9):
        assert gl(model, node, node + 10) == pytest.approx(6.0 * pair, rel=1e-9)


def test_the_values_are_taken_where_the_shell_is_given_them(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        "REAL h = 2.0;\n"
        + plate(1, ', through_cond = "EFFECTIVE", conductance = h')
        + "h = 3.0;\n",
        "T1",
    )
    assert gl(model, 101, 111) == pytest.approx(2.0 * PAIR)


def test_another_kind_keeps_the_build_default_and_is_reported(tmp_path: Path) -> None:
    model, diagnostics = build(
        tmp_path, plate(1, ', through_cond = "USER", conductance = 9.0'), "T1"
    )
    assert gl(model, 101, 111) == pytest.approx(BULK)
    assert "ERG_THROUGH_THICKNESS" in diagnostics.codes()


def test_a_side_on_one_node_is_joined_per_face_pair(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path, plate(1, ', ndelta2 = 0, through_cond = "EFFECTIVE", conductance = 1.5'), "T1"
    )
    assert gl(model, 101, 111) == pytest.approx(1.5 * PAIR)
    assert gl(model, 102, 111) == pytest.approx(1.5 * PAIR)


# A box through the plate (x 0.3 to 0.5): half of the second cell is cut away.
_HOLE = (
    "GEOMETRY H;\nH = SHELL_BOX(point1 = [0.3, 0.9, -0.1], point2 = [0.5, 0.9, -0.1], "
    "point3 = [0.3, 1.4, -0.1], point4 = [0.3, 0.9, 0.1], sense = -1);\n"
    "GEOMETRY CUT;\nCUT = T1 - H;\n"
)


@pytest.mark.parametrize(
    ("setting", "first", "second", "radiative"),
    [
        (', through_cond = "NONE"', 0.0, 0.0, 0.0),
        (', through_cond = "EFFECTIVE", conductance = 4.0, emittance = 0.2', 4.0, 2.0, 0.2),
    ],
)
def test_a_cut_shell_is_joined_over_the_area_that_survives(
    tmp_path: Path, setting: str, first: float, second: float, radiative: float
) -> None:
    model, diagnostics = build(tmp_path, plate(1, setting) + _HOLE, "CUT")
    assert gl(model, 101, 111) == pytest.approx(first * PAIR)
    assert gl(model, 102, 112) == pytest.approx(second * PAIR)
    assert gr(model, 102, 112) == pytest.approx(radiative * PAIR / 2)
    assert "ERG_THROUGH_THICKNESS" not in diagnostics.codes()


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        (', through_cond = "EFFECTIVE", conductance = 4.0', 4.0 * PAIR),
        (', through_cond = "BULK"', BULK),
    ],
)
def test_a_cut_shell_whose_sides_only_radiate_is_joined_too(
    tmp_path: Path, setting: str, expected: float
) -> None:
    radiative = ', side1 = "Radiative", side2 = "Radiative"'
    model, diagnostics = build(tmp_path, plate(1, radiative + setting) + _HOLE, "CUT")
    assert gl(model, 101, 111) == pytest.approx(expected)
    assert gl(model, 102, 112) == pytest.approx(expected / 2)
    assert "ERG_THROUGH_THICKNESS" not in diagnostics.codes()


def test_a_side_with_a_conductivity_table_follows_it_through_the_thickness(
    tmp_path: Path,
) -> None:
    # k = 100 at -73.15 C (200 K), 200 at 126.85 C (400 K).
    path = tmp_path / "model.erg"
    path.write_text(
        "BEGIN_MODEL M\n"
        "REAL k_d[2, 2] = {-73.15, 100.0, 126.85, 200.0};\nPROPERTY k_t;\n"
        'k_t = DEFINE_PROPERTY(data = k_d, dependence = "TEMPERATURE");\n'
        "BULK B = [2700.0, 900.0, k_t];\n"
        + plate(1, ', side1 = "Radiative", side2 = "Radiative"')
        + "M = T1;\nEND_MODEL\n",
        encoding="utf-8",
    )
    model = pc.ThermalModel("M")
    model.gmm.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)
    options = pc.conduction.TmmBuildOptions()
    options.initial_temperature = 300.0
    report = model.build_tmm_from_gmm(options)
    assert report.conductance_formulas >= 1
    # k(300 K) = 150: the two half-slabs of 1 mm each in series.
    assert gl(model, 101, 111) == pytest.approx(150.0 * PAIR / 0.002, rel=1e-9)


def test_the_setting_survives_a_write(tmp_path: Path) -> None:
    model, _ = build(
        tmp_path,
        plate(1)
        + plate(2, ', through_cond = "NONE"')
        + plate(3, ', through_cond = "EFFECTIVE", conductance = 12.5, emittance = 0.03'),
        "T1 + T2 + T3",
    )
    path = tmp_path / "written.erg"
    model.gmm.io.write_esatan_erg(path, on_diagnostic=lambda _note: None)
    text = path.read_text(encoding="utf-8")
    assert text.count("through_cond") == 2  # BULK is the format's own default

    back = pc.ThermalModel("M")
    back.gmm.io.read_esatan_erg(path, on_diagnostic=lambda _note: None)
    back.build_tmm_from_gmm()
    for p in (1, 2, 3):
        for cell in (1, 2):
            pair = (100 * p + cell, 100 * p + 10 + cell)
            assert gl(back, *pair) == pytest.approx(gl(model, *pair), rel=1e-6)
            assert gr(back, *pair) == pytest.approx(gr(model, *pair), rel=1e-6)
    assert gl(back, 101, 111) == pytest.approx(BULK)
    assert gl(back, 201, 211) == 0.0
    assert gl(back, 301, 311) == pytest.approx(12.5 * PAIR)


def test_two_sides_the_core_leaves_apart_are_written_apart(tmp_path: Path) -> None:
    """The core's default joins two conducting sides only; ESATAN's BULK any two active ones."""
    mesh = pc.gmm.ThermalMesh()
    mesh.radiative_active_side = pc.gmm.ActiveSide.BOTH
    mesh.conductive_active_side = pc.gmm.ActiveSide.SIDE1
    mesh.node1_start, mesh.node2_start = 1, 11
    bulk = pc.gmm.BulkMaterial("B", 2700.0, K, 900.0)
    mesh.side1_material = mesh.side2_material = bulk
    mesh.side1_thick = mesh.side2_thick = 0.001
    model = pc.ThermalModel("M")
    shape = pc.gmm.Rectangle((0, 0, 0), (0.2, 0, 0), (0, 0.3, 0))
    model.gmm.add(pc.gmm.GeometryItem("P", shape, mesh))
    path = tmp_path / "written.erg"
    model.gmm.io.write_esatan_erg(path, on_diagnostic=lambda _note: None)
    assert 'through_cond = "NONE"' in path.read_text(encoding="utf-8")
