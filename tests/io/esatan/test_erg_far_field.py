"""The far-field conductance of a solid-cylinder cell's cross-section to one of its arcs.

The finite-element solve converges, as its mesh is refined, to the closed forms
of the three continuum problems it discretises: a disc heated at its centre, a
wedge heated at its apex, and a ring heated through one arc and held on the
other.  The mesh the reader uses (12 divisions) is a fixed, coarser one.
"""

from __future__ import annotations

import math

import pytest

from pycanha.io.esatan.geometry.far_field import DIVISIONS, arc_conductance


def ring_to_outer(inner: float, outer: float) -> float:
    """Heat entering uniformly through the inner arc, the outer arc held: Q over mean T."""
    spread = outer**2 - inner**2
    return 2.0 * math.pi * spread / (0.5 * spread - inner**2 * math.log(outer / inner))


def ring_to_inner(inner: float, outer: float) -> float:
    """Heat entering uniformly through the outer arc, the inner arc held: Q over mean T."""
    spread = outer**2 - inner**2
    return 2.0 * math.pi * spread / (outer**2 * math.log(outer / inner) - 0.5 * spread)


@pytest.mark.parametrize(
    ("span", "inner", "to_outer", "exact"),
    [
        (2.0 * math.pi, 0.0, True, 4.0 * math.pi),  # a disc heated at its centre
        (math.pi / 2.0, 0.0, True, math.pi),  # a wedge heated at its apex: twice its angle
        (2.0 * math.pi / 3.0, 0.0, True, 4.0 * math.pi / 3.0),
        (2.0 * math.pi, 0.5, True, ring_to_outer(0.5, 1.0)),
        (2.0 * math.pi, 0.5, False, ring_to_inner(0.5, 1.0)),
        (2.0 * math.pi, 0.25, False, ring_to_inner(0.25, 1.0)),
    ],
)
def test_the_solve_converges_to_the_continuum_conductance(
    span: float, inner: float, *, to_outer: bool, exact: float
) -> None:
    errors = [
        abs(arc_conductance(span, inner, 1.0, to_outer=to_outer, divisions=n) / exact - 1.0)
        for n in (12, 24, 48)
    ]
    assert errors[0] > errors[1] > errors[2]
    # Second order: halving the mesh divides the error by about four.
    assert errors[1] / errors[2] == pytest.approx(4.0, rel=0.25)
    assert errors[2] < 2e-3


def test_a_ring_sector_tends_to_its_share_of_the_ring() -> None:
    # A sector of a ring heated through one arc is the same continuum problem
    # over a narrower angle; each mesh has its own divisions around.
    whole = arc_conductance(2.0 * math.pi, 0.4, 1.0, to_outer=True, divisions=48)
    quarter = arc_conductance(math.pi / 2.0, 0.4, 1.0, to_outer=True, divisions=48)
    assert quarter == pytest.approx(whole / 4.0, rel=2e-3)


def test_the_conductance_depends_on_the_ratio_of_the_radii_only() -> None:
    for span, inner, outer in ((math.pi, 0.0, 0.05), (2.0, 0.03, 0.09)):
        scaled = arc_conductance(span, 10.0 * inner, 10.0 * outer, to_outer=True)
        assert arc_conductance(span, inner, outer, to_outer=True) == pytest.approx(
            scaled, rel=1e-12
        )


def test_the_reader_mesh_has_twelve_divisions() -> None:
    assert DIVISIONS == 12
    coarse = arc_conductance(2.0 * math.pi, 0.0, 1.0, to_outer=True)
    assert coarse == arc_conductance(2.0 * math.pi, 0.0, 1.0, to_outer=True, divisions=12)
    # The coarse mesh overestimates the disc's conductance by under two per cent.
    assert 4.0 * math.pi < coarse < 1.02 * 4.0 * math.pi


@pytest.mark.parametrize(
    ("span", "inner", "outer", "to_outer"),
    [
        (0.0, 0.0, 1.0, True),
        (7.0, 0.0, 1.0, True),
        (1.0, 1.0, 1.0, True),
        (1.0, 0.0, 1.0, False),
    ],
)
def test_a_cell_that_is_not_one_is_refused(
    span: float, inner: float, outer: float, *, to_outer: bool
) -> None:
    with pytest.raises(ValueError, match=r"span|radii|axis"):
        arc_conductance(span, inner, outer, to_outer=to_outer)
