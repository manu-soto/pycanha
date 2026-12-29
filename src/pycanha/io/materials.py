"""What an exchange format needs to know of a model's materials."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    import pycanha_core as pcc

#: What a material holds besides its name, of either kind.
_VALUES: Final = (
    "th_optical_properties",
    "emissivity_ir_table",
    "absorptivity_solar_table",
    "density",
    "conductivity",
    "specific_heat",
    "conductivity_table",
    "specific_heat_table",
)


def _same_value(one: object, other: object) -> bool:
    """Whether two values are written as one: numbers apart from the last digits."""
    if one is None or other is None or isinstance(one, str):
        return one == other
    return np.allclose(one, other, rtol=1e-9, atol=0.0)  # type: ignore[arg-type]


def same_material(
    one: pcc.gmm.OpticalMaterial | pcc.gmm.BulkMaterial,
    other: pcc.gmm.OpticalMaterial | pcc.gmm.BulkMaterial,
) -> bool:
    """Whether two materials are one: the same name, kind and values.

    A model may hold any number of materials under one name, and a file format
    in which the name is the material must not take one for the other.
    """
    return one is other or (
        one.name == other.name
        and all(
            _same_value(getattr(one, name, None), getattr(other, name, None)) for name in _VALUES
        )
    )
