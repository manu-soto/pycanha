"""Numbers and tables of them as the values of a JSON file, and back."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from numpy.typing import NDArray


def json_numbers(values: NDArray[np.float64]) -> list[Any]:
    """The values as JSON numbers; JSON has none for those that are not finite: their text."""
    if values.ndim > 1:
        return [json_numbers(row) for row in values]
    listed: list[Any] = values.tolist()
    if not np.isfinite(values).all():
        listed = [v if math.isfinite(v) else repr(v) for v in listed]
    return listed


def floats(values: Iterable[float | str]) -> NDArray[np.float64]:
    """The values that :func:`json_numbers` was given."""
    return np.array([float(value) for value in values], dtype=np.float64)


def json_table(data: pcc.tmm.LookupTable1D) -> dict[str, Any]:
    """A table by its points and what it does between them and beyond."""
    return {
        "interpolation": data.interpolation_method.name,
        "extrapolation": data.extrapolation_method.name,
        "x": json_numbers(np.asarray(data.x)),
        "y": json_numbers(np.asarray(data.y)),
    }


def read_table(saved: Mapping[str, Any]) -> pcc.tmm.LookupTable1D:
    """The table that :func:`json_table` was given."""
    return pcc.tmm.LookupTable1D(
        floats(saved["x"]),
        floats(saved["y"]),
        pcc.tmm.InterpolationMethod[saved["interpolation"]],
        pcc.tmm.ExtrapolationMethod[saved["extrapolation"]],
    )
