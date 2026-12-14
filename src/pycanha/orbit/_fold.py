"""Planet infrared and albedo of a planet of uniform properties, folded over a whole time line.

The arithmetic is that of the view-by-view fold in :mod:`pycanha.orbit.planet` (the same
samples, the same coverage of each sample's cap by the planet's disc, the same point seen),
arranged so that numpy does less work per position:

* the samples are laid out by cell (``cells x samples per cell``, padded with weightless
  samples) and only the cells that may see the planet are examined, found from the cells'
  centres and the widest cell. The cap test is made only in the cells the limb may cross: the
  others lie wholly inside the disc, and their infrared coverage is their samples' known total;
* the Sun's cosine at the point seen is ``(coef (d . s) - c . s) inv``, linear in the Sun
  direction ``s``;
* a view shared by many positions (a nadir-pointed circular orbit) sums the samples of each
  cell once: at each position a cell whose points are all lit, or all dark, costs one product
  with that sum, and only the cells the terminator crosses are summed sample by sample;
* cells are mapped to the nodes with one matrix product for a block of positions.

No intermediate array holds more than about 4 million numbers.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from scipy.sparse import csr_matrix

from .eclipse import cap_overlap_rad

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray
    from scipy.sparse import csr_array

#: Numbers in the largest intermediate array.
_BLOCK = 1 << 22
#: A view seen from at least this many positions sums its cells once for all of them.
_SHARED = 8
#: Angular margin [rad] of the cell tests: far above round-off, far below a cell.
_MARGIN = 1e-9


@dataclass(frozen=True, eq=False, kw_only=True)
class GridSamples:
    """The samples of a direction grid, grouped by bin, as the fold reads them."""

    directions: NDArray[np.float64]
    share: NDArray[np.float64]
    radius: NDArray[np.float64]
    cos_radius: NDArray[np.float64]
    sin_radius: NDArray[np.float64]
    bins: NDArray[np.int64]
    n_bins: int


@dataclass(frozen=True, eq=False)
class _Layout:
    """The samples by cell (non-empty bins), padded to the same count with weightless samples."""

    bin: NDArray[np.int64]  # (cells,)
    centre: NDArray[np.float64]  # (cells, 3)
    widest: float  # every sample's cap lies within this angle of its cell's centre
    direction: NDArray[np.float64]  # (cells, k, 3)
    share: NDArray[np.float64]  # (cells, k), 0 on padding
    share_sum: NDArray[np.float64]  # (cells,)
    # no padding and one share for all the samples of a cell (true of the grids pycanha
    # builds): a cell's sum of share * x is then its share times the plain sum of x
    uniform: bool
    cell_share: NDArray[np.float64]  # (cells,)
    radius: NDArray[np.float64]
    cos_radius: NDArray[np.float64]
    sin_radius: NDArray[np.float64]
    valid: NDArray[np.bool_]


def _layout(g: GridSamples) -> _Layout:
    first = np.flatnonzero(np.r_[True, np.diff(g.bins) != 0])
    count = np.diff(np.r_[first, g.bins.size])
    n_cells, k = first.size, int(count.max())
    total = np.add.reduceat(g.directions, first, axis=0)
    centre = total / np.linalg.norm(total, axis=1, keepdims=True)
    cell = np.repeat(np.arange(n_cells), count)
    slot = np.arange(g.bins.size) - np.repeat(first, count)
    chord = np.linalg.norm(g.directions - centre[cell], axis=1)
    widest = float((2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0)) + g.radius).max())

    def padded(values: NDArray[np.float64], fill: float) -> NDArray[np.float64]:
        out = np.full((n_cells, k), fill)
        out[cell, slot] = values
        return out

    direction = np.repeat(centre[:, None, :], k, axis=1)
    direction[cell, slot] = g.directions
    valid = np.zeros((n_cells, k), dtype=bool)
    valid[cell, slot] = True
    share = padded(g.share, 0.0)
    # a padding sample is a point (no cap) with no weight: never on the limb, adds nothing
    return _Layout(
        bin=g.bins[first].astype(np.int64),
        centre=centre,
        widest=widest,
        direction=direction,
        share=share,
        share_sum=share.sum(axis=1),
        uniform=bool(valid.all() and np.all(share == share[:, :1])),
        cell_share=share[:, 0].copy(),
        radius=padded(g.radius, 0.0),
        cos_radius=padded(g.cos_radius, 1.0),
        sin_radius=padded(g.sin_radius, 0.0),
        valid=valid,
    )


@dataclass(frozen=True, eq=False)
class _View:
    """One view of the planet, for the cells near its disc.

    A sample's albedo term is ``share * cover * max(0, coef (d.s) - c.s) * inv``. Away from the
    limb a sample is wholly covered and its point is on the sphere (``inv = 1 / radius``); the
    rows the limb may cross keep their samples' ``cover * inv * radius`` in ``limb_factor``.
    """

    cells: NDArray[np.int64]  # (C,) into the layout
    covered: NDArray[
        np.float64
    ]  # (C,): the cell's covered share (its samples' share times their cover)
    coef: NDArray[np.float64]  # (C, k)
    limb: NDArray[np.int64]  # rows of cells the limb may cross
    limb_factor: NDArray[np.float64]  # (rows, k): cover * inv * radius
    limb_inv: NDArray[np.float64]  # (rows, k): inv


def _partial_overlap(
    alpha: float, rho: NDArray[np.float64], gamma: NDArray[np.float64]
) -> NDArray[np.float64]:
    """eclipse.cap_overlap_rad for caps across each other's edge: |alpha - rho| < gamma."""
    ca, sa = math.cos(alpha), math.sin(alpha)
    cb, sb = np.cos(rho), np.sin(rho)
    cg, sg = np.cos(gamma), np.sin(gamma)
    t1 = np.arccos(np.clip((cg - ca * cb) / (sa * sb), -1.0, 1.0))
    t2 = np.arccos(np.clip((cb - cg * ca) / (sg * sa), -1.0, 1.0))
    t3 = np.arccos(np.clip((ca - cg * cb) / (sg * sb), -1.0, 1.0))
    return np.asarray(2.0 * (math.pi - t1 - ca * t2 - cb * t3), dtype=np.float64)


def _view(
    lay: _Layout,
    centre: NDArray[np.float64],
    radius: float,
    sun: NDArray[np.float64] | None,
) -> tuple[_View, NDArray[np.float64] | None]:
    """The view from ``centre``; with ``sun`` (3,), also each sample's cosine to it, ``d . s``."""
    dist = math.sqrt(float(centre @ centre))
    axis = centre / dist
    alpha = math.asin(min(1.0, radius / dist))
    cos_a, sin_a = math.cos(alpha), math.sin(alpha)
    cos_centre = lay.centre @ axis
    cells = np.flatnonzero(cos_centre > math.cos(min(math.pi, alpha + lay.widest + _MARGIN)))
    reach = alpha - lay.widest - _MARGIN
    limb = np.flatnonzero(cos_centre[cells] < (math.cos(reach) if reach > 0.0 else 2.0))
    d = lay.direction[cells]
    k = d.shape[1]
    flat = d.reshape(-1, 3)
    cg = (flat @ axis).reshape(-1, k)
    ds = None if sun is None else (flat @ sun).reshape(-1, k)
    covered = lay.share_sum[cells]
    # the point seen: on the sphere, or the limb point nearest to a sample that passes by
    coef = cg * dist
    disc = coef * coef
    disc -= dist * dist - radius * radius
    factor = np.ones((limb.size, k))
    inv = np.full((limb.size, k), 1.0 / radius)
    # the samples that pass by the planet, and their coef: set in the rows the limb may cross
    off, b_off = np.zeros((limb.size, k), dtype=bool), np.zeros(0)
    if limb.size:
        # the per-sample coverage of planet._planet_view, in the rows the limb may cross
        c, at = cg[limb], cells[limb]
        cr, sr = lay.cos_radius[at], lay.sin_radius[at]
        inner = c >= np.where(sr <= sin_a, cos_a * cr + sin_a * sr, 2.0)
        outer = c <= cos_a * cr - sin_a * sr
        cover = inner.astype(np.float64)
        edge = ~inner & ~outer
        if edge.any():
            rho = lay.radius[at][edge]
            gamma = np.arccos(np.clip(c[edge], -1.0, 1.0))
            partial = np.abs(alpha - rho) < gamma
            area = (
                _partial_overlap(alpha, rho, gamma)
                if partial.all()
                else cap_overlap_rad(alpha, rho, gamma)
            )
            cover[edge] = area / (4.0 * math.pi * np.sin(rho / 2.0) ** 2)
        covered[limb] = (lay.share[at] * cover).sum(axis=1)
        dl = disc[limb]
        off = dl < 0.0
        b_off = coef[limb][off]
        if off.any():
            inv[off] = 1.0 / np.sqrt(np.clip(dist * dist - b_off * b_off, 1e-300, None))
        factor = cover * inv * radius
        np.maximum(dl, 0.0, out=dl)
        disc[limb] = dl
    np.sqrt(disc, out=disc)
    coef -= disc
    if off.any():
        rows = coef[limb]
        rows[off] = b_off
        coef[limb] = rows
    view = _View(
        cells=cells, covered=covered, coef=coef, limb=limb, limb_factor=factor, limb_inv=inv
    )
    return view, ds


class _Columns:
    """Columns of per-bin values, mapped to the nodes a block at a time.

    The map stays a sparse matrix: its product with a block of columns is scipy's own loop,
    which does not depend on how a BLAS library shares out its threads.
    """

    def __init__(
        self,
        n_bins: int,
        width: int,
        maps: csr_matrix,
        out: NDArray[np.float64],
    ) -> None:
        self._a = np.zeros((n_bins, width))
        self._who: list[NDArray[np.int64]] = []
        self._scale: list[NDArray[np.float64]] = []
        self._maps, self._out = maps, out

    def add(
        self,
        bins: NDArray[np.int64],
        values: NDArray[np.float64],
        who: NDArray[np.int64],
        scale: NDArray[np.float64],
    ) -> None:
        """Values per cell (at ``bins``) for the positions ``who``, each scaled by its ``scale``."""
        col = len(self._who)
        self._a[bins, col] = values
        self._who.append(who)
        self._scale.append(scale)
        if col + 1 == self._a.shape[1]:
            self.flush()

    def flush(self) -> None:
        n = len(self._who)
        if n == 0:
            return
        q = np.asarray(self._maps @ self._a[:, :n], dtype=np.float64)  # (nodes, columns)
        for col, (who, scale) in enumerate(zip(self._who, self._scale, strict=True)):
            self._out[who] = scale[:, None] * q[:, col]
        self._a[:, :n] = 0.0
        self._who.clear()
        self._scale.clear()


def fold(
    g: GridSamples,
    *,
    centre: NDArray[np.float64],
    sun_body: NDArray[np.float64],
    radius: float,
    infrared: csr_matrix | None,
    solar: csr_matrix | None,
    ir_flux: float,
    albedo_flux: NDArray[np.float64],
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Infrared and albedo absorbed per position and node, ``(positions, nodes)`` each.

    ``ir_flux`` is the planet's emitted flux [W/m^2]; ``albedo_flux[k]`` the albedo times
    the solar constant at position ``k``. A band whose map is ``None`` is not computed;
    each band has the rows of its own map.
    """
    n = centre.shape[0]
    q_ir = None if infrared is None else np.zeros((n, sparse_shape(infrared)[0]))
    q_alb = None if solar is None else np.zeros((n, sparse_shape(solar)[0]))
    lay = _layout(g)
    width = max(1, min(256, _BLOCK // g.n_bins))
    m_ir, m_sol = infrared, solar
    ir_cols = None if m_ir is None or q_ir is None else _Columns(g.n_bins, width, m_ir, q_ir)
    alb_cols = None if m_sol is None or q_alb is None else _Columns(g.n_bins, width, m_sol, q_alb)
    ir_scale = np.full(n, ir_flux)
    # positions that see the planet from the same body-frame place share a view, as in the
    # view-by-view fold
    _, first, group = np.unique(np.round(centre, 3), axis=0, return_index=True, return_inverse=True)
    group = group.reshape(-1)
    members = np.argsort(group, kind="stable")
    ptr = np.r_[0, np.cumsum(np.bincount(group, minlength=first.size))]
    for v in range(first.size):
        who = members[ptr[v] : ptr[v + 1]]
        c = centre[first[v]]
        shared = who.size >= _SHARED
        sun = None if shared or alb_cols is None else sun_body[who[0]]
        view, ds = _view(lay, c, radius, sun)
        if view.cells.size == 0:
            continue
        if ir_cols is not None:
            ir_cols.add(lay.bin[view.cells], view.covered, who, ir_scale[who])
        if alb_cols is not None and m_sol is not None and q_alb is not None:
            if shared:
                _shared_albedo(lay, view, c, who, sun_body, m_sol, albedo_flux, q_alb, radius)
            else:
                _few_albedo(lay, view, ds, c, who, sun_body, albedo_flux, radius, alb_cols)
    for cols in (ir_cols, alb_cols):
        if cols is not None:
            cols.flush()
    return q_ir, q_alb


type Fold = Callable[..., tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]]

#: The largest index of the engine's 32-bit sparse indices.
_ENGINE_INDEX = np.iinfo(np.int32).max


def sparse_shape(m: csr_matrix | csr_array) -> tuple[int, ...]:
    """The shape of a sparse matrix, ``m.shape``.

    scipy sets it when the matrix is built, always a tuple of ints, but leaves the
    property unannotated, and a type checker infers it from the ``None`` the base
    class starts with.
    """
    return cast("tuple[int, ...]", m.shape)


def _engine_map(m: csr_matrix | csr_array | None) -> csr_matrix | Literal[False] | None:
    """A map as the engine reads it in place.

    A csr_matrix of float64 values and 32-bit indices: the map itself when it is one,
    else a copy; ``False`` when it is too large for 32-bit indices.
    """
    if m is None:
        return None
    if m.nnz > _ENGINE_INDEX or max(sparse_shape(m)) > _ENGINE_INDEX:
        return False
    out = m if type(m) is csr_matrix else csr_matrix(m)
    if out.dtype != np.float64:
        out = out.astype(np.float64)
    if out.indices.dtype != np.int32 or out.indptr.dtype != np.int32:
        out = out.copy() if out is m else out
        out.indices = out.indices.astype(np.int32)
        out.indptr = out.indptr.astype(np.int32)
    return out


@functools.cache
def engine_fold() -> Fold | None:
    """The radiative engine's compiled fold, with :func:`fold`'s arguments, or ``None``.

    ``fold_distant_sphere`` of pycanha-core does the same arithmetic in C++, on
    all the cores; the result equals :func:`fold`'s to round-off. The engine reads
    the maps in place and the loads are scaled in the engine's own result arrays,
    so the fold needs no more memory than :func:`fold` beyond the engine's
    column-major copy of the maps.
    """
    from pycanha import radiative  # noqa: PLC0415 - the engine is loaded on first use

    # untyped on purpose: the fold is newer than some engines' type stubs
    engine: Any = radiative
    if not hasattr(engine, "fold_distant_sphere"):
        return None

    def run(
        g: GridSamples,
        *,
        centre: NDArray[np.float64],
        sun_body: NDArray[np.float64],
        radius: float,
        infrared: csr_matrix | None,
        solar: csr_matrix | None,
        ir_flux: float,
        albedo_flux: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
        maps = [_engine_map(m) for m in (infrared, solar)]
        if any(m is False for m in maps):
            return fold(
                g,
                centre=centre,
                sun_body=sun_body,
                radius=radius,
                infrared=infrared,
                solar=solar,
                ir_flux=ir_flux,
                albedo_flux=albedo_flux,
            )
        # positions that see the planet from the same body-frame place share a view
        _, first, group = np.unique(
            np.round(centre, 3), axis=0, return_index=True, return_inverse=True
        )
        samples = engine.DirectionSamples(
            np.ascontiguousarray(g.directions, dtype=np.float64),
            np.ascontiguousarray(g.share, dtype=np.float64),
            np.ascontiguousarray(g.radius, dtype=np.float64),
            np.ascontiguousarray(g.bins, dtype=np.int32),
        )
        result = engine.fold_distant_sphere(
            samples,
            np.ascontiguousarray(centre[first[group.reshape(-1)]], dtype=np.float64),
            np.ascontiguousarray(sun_body, dtype=np.float64),
            float(radius),
            *maps,
        )
        # views of the engine's result, scaled in place: no copy of the loads
        q_ir = q_alb = None
        if infrared is not None:
            q_ir = np.asarray(result.emitted)
            q_ir *= ir_flux
        if solar is not None:
            q_alb = np.asarray(result.reflected)
            q_alb *= albedo_flux[:, None]
        return q_ir, q_alb

    return run


def _few_albedo(
    lay: _Layout,
    view: _View,
    ds: NDArray[np.float64] | None,
    c: NDArray[np.float64],
    who: NDArray[np.int64],
    sun_body: NDArray[np.float64],
    albedo_flux: NDArray[np.float64],
    radius: float,
    cols: _Columns,
) -> None:
    """Albedo of the positions of a view seen from a few positions, one position at a time."""
    bins = lay.bin[view.cells]
    # per cell after the samples are summed when uniform, else per sample
    scale = (lay.cell_share if lay.uniform else lay.share)[view.cells] / radius
    ones = np.ones(view.coef.shape[1])  # a row sum as a product: faster than a short-axis sum
    d_all = None
    for j, p in enumerate(who):
        s = sun_body[p]
        if j == 0 and ds is not None:
            x = ds
        else:
            d_all = lay.direction[view.cells] if d_all is None else d_all
            x = (d_all.reshape(-1, 3) @ s).reshape(view.coef.shape)
        # share * cover * max(0, coef (d.s) - c.s) * inv, summed over each cell's samples
        x *= view.coef
        x -= float(c @ s)
        np.maximum(x, 0.0, out=x)
        if view.limb.size:
            x[view.limb] *= view.limb_factor
        if lay.uniform:
            value = x @ ones
            value *= scale
        else:
            x *= scale
            value = x @ ones
        cols.add(bins, value, who[j : j + 1], albedo_flux[who[j : j + 1]])


def _shared_albedo(
    lay: _Layout,
    view: _View,
    c: NDArray[np.float64],
    who: NDArray[np.int64],
    sun_body: NDArray[np.float64],
    m_sol: csr_matrix,
    albedo_flux: NDArray[np.float64],
    q_alb: NDArray[np.float64],
    radius: float,
) -> None:
    """Albedo of the many positions of one view: one sum per cell wholly lit or wholly dark."""
    d = lay.direction[view.cells]  # (C, k, 3)
    inv = np.full(view.coef.shape, 1.0 / radius)
    scale = lay.share[view.cells] / radius  # share * cover * inv
    if view.limb.size:
        inv[view.limb] = view.limb_inv
        scale[view.limb] *= view.limb_factor
    # the points' unit normals (coef d - c) inv, their spread about the cell's mean normal, and
    # the cell's sum of scale (coef d - c): a cell whose points are all lit is worth that sum . s
    normal = (view.coef[..., None] * d - c) * inv[..., None]
    valid = lay.valid[view.cells]
    mean = np.einsum("ck,ckx->cx", valid.astype(np.float64), normal)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    spread = np.where(valid, np.linalg.norm(normal - mean[:, None, :], axis=2), 0.0).max(axis=1)
    total = np.einsum("ck,ckx->cx", scale * view.coef, d) - np.outer(scale.sum(axis=1), c)
    sub = m_sol[:, lay.bin[view.cells]]
    n_cells = view.cells.size
    both = np.concatenate([total, mean])  # (2C, 3): one product gives the sums and the tests
    lit_above = spread[:, None]
    step = max(1, _BLOCK // (16 * n_cells))  # positions per product, in cache
    for j in range(0, who.size, step):
        part = who[j : j + step]
        s = sun_body[part].T  # (3, P)
        zy = both @ s
        value, y = zy[:n_cells], zy[n_cells:]
        # every point of a cell is lit when y > spread, dark when y < -spread
        value *= y > lit_above
        ci, pi = np.nonzero(np.abs(y) <= lit_above)
        if ci.size:
            sp = s.T[pi]  # (pairs, 3)
            x = view.coef[ci] * np.einsum("ckx,cx->ck", d[ci], sp) - (sp @ c)[:, None]
            np.maximum(x, 0.0, out=x)
            value[ci, pi] = (x * scale[ci]).sum(axis=1)
        q_alb[part] = np.asarray(sub @ value, dtype=np.float64).T * albedo_flux[part][:, None]
