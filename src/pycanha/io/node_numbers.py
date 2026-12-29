"""Node numbers of a surface's faces, as a first number and a step along each direction."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["start_and_steps"]


def start_and_steps(
    numbers: Sequence[int | None], columns: int
) -> tuple[int, int, int | None] | None:
    """The start and the steps along each direction that give *numbers*, or None if none does.

    *numbers* run direction 1 fastest, *columns* of them to a row.  The second
    step is None when one increment gives them all, row after row.  A step may
    be negative: a surface may number its cells downwards.
    """
    if not numbers or any(number is None for number in numbers):
        return None
    values = [number for number in numbers if number is not None]
    start = values[0]
    step = values[1] - start if len(values) > 1 else 1
    if all(value == start + position * step for position, value in enumerate(values)):
        return start, step, None
    if not 1 < columns < len(values):
        return None
    row_step = values[columns] - start
    if any(
        value != start + position % columns * step + position // columns * row_step
        for position, value in enumerate(values)
    ):
        return None
    return start, step, row_step
