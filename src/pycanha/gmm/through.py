"""How a shell's two sides are joined through its thickness.

The conduction build joins the two sides of a face pair whose sides carry
separate nodes by the conductance of the two half-slabs in series, when both
sides conduct.  A shell may ask for something else, as ESATAN's ``through_cond``
attribute does: ``"BULK"`` -- the half-slabs in series whether the sides conduct
or only radiate; ``"NONE"`` -- no conductor through the thickness;
``"EFFECTIVE"`` -- a conductor of ``conductance`` times the face pair's area
and a radiative conductor of ``emittance`` times it.  A
:class:`~pycanha.gmm.GeometryModel` keeps these settings, by shell, in
:attr:`~pycanha.gmm.GeometryModel.through_thickness`, and the conduction build
applies them after the core build.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = ["ThroughThickness", "ThroughThicknessKind"]

ThroughThicknessKind = Literal["BULK", "NONE", "EFFECTIVE"]


@dataclass(frozen=True)
class ThroughThickness:
    """The through-thickness setting of one shell, by its name in the model.

    ``conductance`` is per unit area [W/(m2 K)] and ``emittance`` the effective
    emissivity of the gap; both are used by ``"EFFECTIVE"`` only.
    """

    item: str
    kind: ThroughThicknessKind = "BULK"
    conductance: float = 0.0
    emittance: float = 0.0
