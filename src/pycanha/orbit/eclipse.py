"""Planet shadow: how much of the Sun a spacecraft sees.

At planet scale the spacecraft is a point, so the shadow depends on three
angles seen from it: ``gamma`` between the planet's centre and the Sun,
``alpha`` the planet's angular radius and ``beta`` the Sun's. Three models:

* :attr:`EclipseModel.CYLINDRICAL` -- the Sun infinitely far along the
  planet-to-Sun line: the shadow is a cylinder of the planet's radius. Binary.
* :attr:`EclipseModel.SUN_CENTRE` -- the line from the spacecraft to the Sun
  (to its centre, at its finite distance, unless the Sun is taken as
  infinitely far) is blocked by the planet. Binary; the shadow widens slightly
  with the distance behind the planet.
* :attr:`EclipseModel.PENUMBRA` -- the visible fraction of the solar disc,
  from the exact overlap of the two discs on the sky (two spherical caps), so
  that the light fades through the penumbra instead of switching.

The planet is a sphere and has no atmosphere.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

from ._geometry import angle_between

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike, NDArray

__all__ = ["EclipseModel"]


class EclipseModel(StrEnum):
    """How the planet's shadow is computed."""

    CYLINDRICAL = "cylindrical"
    """Binary; Sun infinitely far along the planet-to-Sun line."""

    SUN_CENTRE = "sun_centre"
    """Binary; the line of sight to the Sun's centre is blocked."""

    PENUMBRA = "penumbra"
    """Fraction of the solar disc in view, through umbra and penumbra."""


#: Event names per crossing function: (when it turns negative, when it turns positive).
_EVENT_NAMES = {
    "shadow": ("eclipse_entry", "eclipse_exit"),
    "penumbra": ("penumbra_entry", "penumbra_exit"),
    "umbra": ("umbra_entry", "umbra_exit"),
}


def cap_overlap_rad(alpha: ArrayLike, beta: ArrayLike, gamma: ArrayLike) -> NDArray[np.float64]:
    """Solid angle [sr] shared by two spherical caps.

    Caps of angular radii ``alpha`` and ``beta`` [rad] whose centres are
    ``gamma`` [rad] apart. Exact for any sizes up to a hemisphere each.
    """
    a, b, g = np.broadcast_arrays(
        np.asarray(alpha, dtype=np.float64),
        np.asarray(beta, dtype=np.float64),
        np.asarray(gamma, dtype=np.float64),
    )
    out = np.zeros(a.shape)
    small = np.minimum(a, b)
    inside = g <= np.abs(a - b)
    out[inside] = 4.0 * math.pi * np.sin(small[inside] / 2.0) ** 2
    part = ~inside & (g < a + b)
    if np.any(part):
        ap, bp, gp = a[part], b[part], g[part]
        ca, cb, cg = np.cos(ap), np.cos(bp), np.cos(gp)
        sa, sb, sg = np.sin(ap), np.sin(bp), np.sin(gp)

        def acos(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.arccos(np.clip(x, -1.0, 1.0))

        out[part] = 2.0 * (
            math.pi
            - acos((cg - ca * cb) / (sa * sb))
            - ca * acos((cb - cg * ca) / (sg * sa))
            - cb * acos((ca - cg * cb) / (sg * sb))
        )
    return np.clip(out, 0.0, None)


def _shadow_angles(
    position: NDArray[np.float64],
    light_direction: NDArray[np.float64],
    sun_distance: NDArray[np.float64],
    planet_radius: float,
    sun_radius: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``gamma, alpha, beta`` [rad] at each position.

    ``light_direction`` points from the spacecraft to the Sun and
    ``sun_distance`` is the distance from the spacecraft to the Sun's centre.
    """
    distance = np.linalg.norm(position, axis=-1)
    gamma = angle_between(-position, light_direction)
    alpha = np.arcsin(np.clip(planet_radius / distance, 0.0, 1.0))
    beta = np.arcsin(np.clip(sun_radius / sun_distance, 0.0, 1.0))
    return gamma, alpha, beta


def _crossing_functions(
    model: EclipseModel,
    gamma: NDArray[np.float64],
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
) -> dict[str, NDArray[np.float64]]:
    """Continuous functions of the shadow angles, negative inside a shadow region.

    Binary models have one, ``shadow``; the penumbra model has ``penumbra``
    (any part of the Sun hidden) and ``umbra`` (all of it hidden).
    """
    if model is EclipseModel.PENUMBRA:
        return {"penumbra": gamma - (alpha + beta), "umbra": gamma - (alpha - beta)}
    return {"shadow": gamma - alpha}


def _sunlit_fraction(
    model: EclipseModel,
    gamma: NDArray[np.float64],
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fraction of the Sun's light reaching the spacecraft, 0 to 1."""
    if model is EclipseModel.PENUMBRA:
        sun_cap = 4.0 * math.pi * np.sin(beta / 2.0) ** 2
        hidden = cap_overlap_rad(alpha, beta, gamma) / sun_cap
        return np.asarray(np.clip(1.0 - hidden, 0.0, 1.0), dtype=np.float64)
    return np.where(gamma >= alpha, 1.0, 0.0)


def _find_crossings(
    func: Callable[[NDArray[np.float64]], dict[str, NDArray[np.float64]]],
    samples: NDArray[np.float64],
    *,
    iterations: int = 60,
) -> list[tuple[float, str, int]]:
    """Zeros of each crossing function between consecutive ``samples``.

    ``func`` maps an array of abscissae to named function values. Returns
    ``(abscissa, name, direction)`` sorted by abscissa, ``direction`` -1 where
    the function turns negative and +1 where it turns positive. A pair of
    zeros closer together than the sample step may be missed.
    """
    values = func(samples)
    found: list[tuple[float, str, int]] = []
    for name, g in values.items():
        lit = g >= 0.0
        k = np.flatnonzero(lit[:-1] != lit[1:])
        if k.size == 0:
            continue
        lo, hi = samples[k].copy(), samples[k + 1].copy()
        lo_lit = lit[k]
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            mid_lit = func(mid)[name] >= 0.0
            same = mid_lit == lo_lit
            lo = np.where(same, mid, lo)
            hi = np.where(same, hi, mid)
        root = 0.5 * (lo + hi)
        found.extend(
            (float(x), name, -1 if was else 1) for x, was in zip(root, lo_lit, strict=True)
        )
    found.sort(key=lambda item: item[0])
    return found
