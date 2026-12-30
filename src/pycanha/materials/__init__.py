"""A library of spacecraft materials, each value with the public source it comes from.

:data:`BULKS` has the density, the conductivity and the specific heat of metals,
polymers and laminates, and :data:`FINISHES` the solar absorptance and the
infrared emittance of surfaces, new and after an exposure in orbit::

    from pycanha import materials

    print(materials.FINISHES["s13gp_lo1"])          # the values and where they come from

    white = materials.FINISHES["s13gp_lo1"].material()              # beginning of life
    dark = materials.FINISHES["s13gp_lo1"].material("leo_wake")     # after four years
    alloy = materials.BULKS["aluminium_6061_t6"].material(293.15)

    mesh.side1_optical = white
    mesh.side1_material = alloy

The numbers are the ones the sources print; only the units change, to SI. They
are typical values of the samples measured: a project uses those of its own
batches when it has them.

Most sources measure the *normal* emittance, or do not say which. The radiative
calculation takes the *hemispherical* one. They differ by a few hundredths in
paints and films, and the hemispherical one is up to a third higher in bare
metals. ``Finish.emittance`` says which one a value is.
"""

from __future__ import annotations

from ._library import Library, Source
from .bulk import BULKS, Bulk, Curve, Value
from .finishes import FINISHES, Exposure, Finish

__all__ = [
    "BULKS",
    "FINISHES",
    "Bulk",
    "Curve",
    "Exposure",
    "Finish",
    "Library",
    "Source",
    "Value",
]
