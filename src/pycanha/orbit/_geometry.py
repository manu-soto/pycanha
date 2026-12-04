"""Small vectorised helpers shared by the orbit modules.

Every function works on stacks: a vector argument may be ``(3,)`` or
``(n, 3)`` and a matrix ``(3, 3)`` or ``(n, 3, 3)``; the result keeps the
leading dimension.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

__all__ = ["angle_between", "rotation_x", "rotation_y", "rotation_z", "unit"]


def unit(vectors: ArrayLike) -> NDArray[np.float64]:
    """Each vector divided by its length (along the last axis).

    A zero vector raises :class:`ValueError`: a direction cannot be made from it.
    """
    v = np.asarray(vectors, dtype=np.float64)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norm == 0.0):
        msg = "a zero vector has no direction"
        raise ValueError(msg)
    return np.asarray(v / norm, dtype=np.float64)


def angle_between(a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """Angle in radians between vectors, accurate for small and near-pi angles.

    Uses ``atan2(|a x b|, a . b)``, which keeps full precision where the
    arc-cosine of a dot product loses it.
    """
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    cross = np.linalg.norm(np.cross(va, vb), axis=-1)
    dot = np.sum(va * vb, axis=-1)
    return np.asarray(np.arctan2(cross, dot), dtype=np.float64)


def _rotation(axis: int, angle: ArrayLike) -> NDArray[np.float64]:
    ang = np.asarray(angle, dtype=np.float64)
    c, s = np.cos(ang), np.sin(ang)
    out = np.zeros((*ang.shape, 3, 3))
    # The two other axes in cyclic order, so +angle turns i towards j.
    i, j = (axis + 1) % 3, (axis + 2) % 3
    out[..., axis, axis] = 1.0
    out[..., i, i] = c
    out[..., j, j] = c
    out[..., j, i] = s
    out[..., i, j] = -s
    return out


def rotation_x(angle: ArrayLike) -> NDArray[np.float64]:
    """Right-handed rotation matrices about X by ``angle`` radians (``+angle`` turns Y to Z)."""
    return _rotation(0, angle)


def rotation_y(angle: ArrayLike) -> NDArray[np.float64]:
    """Right-handed rotation matrices about Y by ``angle`` radians (``+angle`` turns Z to X)."""
    return _rotation(1, angle)


def rotation_z(angle: ArrayLike) -> NDArray[np.float64]:
    """Right-handed rotation matrices about Z by ``angle`` radians (``+angle`` turns X to Y)."""
    return _rotation(2, angle)
