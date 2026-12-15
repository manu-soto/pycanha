"""Top-level geometry scene container with pyvista convenience methods."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

import numpy as np
import pycanha_core as pcc
import pyvista as pv

from ..plot import picking, polydata, properties
from ..plot.render import render
from ..plot.scene import face_items
from .io import GeometryIo
from .thermalmesh import is_single_node, subdivide

#: Actor name of the time readout, so each frame replaces the previous one.
_TIME_LABEL = "_time_label"

#: Default chordal deviation tolerance, in model length units, for every model
#: this package builds. Only the curved meshers read it - disc, cylinder, cone,
#: sphere, paraboloid - and it refines *within* each ThermalMesh face, so it
#: changes how round a curve looks and how accurately its area is measured
#: without touching the face or node structure. The core ships 1e-3, which draws
#: a 20 mm optic as a 10-sided polygon and under-measures a model's area by
#: ~0.1%; 1e-4 costs roughly twice the triangles and converges the area to
#: within 0.01%.
DEFAULT_DEVIATION_TOLERANCE = 1e-4

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    import numpy.typing as npt

    from .interfaces import EdgeInterface
    from .nongeometric import NonGeometricNode
    from .solids import LumpedSolid
    from .through import ThroughThickness


def _item_node_numbers(item: pcc.gmm.GeometryItem) -> list[int]:
    """All tmm node numbers referenced by an item's ThermalMesh (both sides)."""
    mesh = item.thermal_mesh
    ni = len(mesh.dir1_mesh) - 1
    nj = len(mesh.dir2_mesh) - 1
    return [int(mesh.node_of(i, j, side)) for side in (1, 2) for i in range(ni) for j in range(nj)]


def _describe_item(item: pcc.gmm.GeometryItem) -> str:
    """One-line descriptor of a leaf: primitive, mesh size and node range."""
    mesh = item.thermal_mesh
    ni = max(len(mesh.dir1_mesh) - 1, 0)
    nj = max(len(mesh.dir2_mesh) - 1, 0)
    primitive = type(item.primitive).__name__
    nodes = [n for n in _item_node_numbers(item) if n >= 0]
    node_span = f"nodes {min(nodes)}..{max(nodes)}" if nodes else "nodes -"
    name = item.name or "<anonymous>"
    return f"Item '{name}'  {primitive}  mesh {ni}x{nj} ({ni * nj} faces/side)  {node_span}"


def _format_geometry(
    geometry: pcc.gmm.Geometry, prefix: str, is_last: bool, label: str = ""
) -> list[str]:
    """Recursively format a scene-tree node into indented ASCII lines."""
    connector = "`-- " if is_last else "|-- "
    child_prefix = prefix + ("    " if is_last else "|   ")
    head = prefix + connector + label

    if isinstance(geometry, pcc.gmm.GeometryItem):
        return [head + _describe_item(geometry)]

    if isinstance(geometry, pcc.gmm.GeometryGroupCutted):
        name = geometry.name or "<anonymous>"
        lines = [head + f"CutGroup '{name}'"]
        tagged = [("[target] ", t) for t in geometry.targets]
        tagged += [("[cutter] ", c) for c in geometry.cutters]
        for idx, (role, child) in enumerate(tagged):
            lines.extend(_format_geometry(child, child_prefix, idx == len(tagged) - 1, role))
        return lines

    if isinstance(geometry, pcc.gmm.GeometryGroup):
        name = geometry.name or "<anonymous>"
        lines = [head + f"Group '{name}'"]
        children = list(geometry.children)
        for idx, child in enumerate(children):
            lines.extend(_format_geometry(child, child_prefix, idx == len(children) - 1))
        return lines

    return [head + type(geometry).__name__]


class GeometryModel(pcc.gmm.GeometryModel):
    """Object-centric scene container that owns the world mesh.

    Adds pyvista convenience on top of the pycanha-core model
    (:meth:`plot`, :meth:`to_polydata`, :meth:`plot_node_range`), geometry
    import/export through :attr:`io`, plus a textual view of the scene
    hierarchy (:meth:`format_tree` / :meth:`print_tree`).

    Also starts from :data:`DEFAULT_DEVIATION_TOLERANCE` rather than the core's
    coarser meshing default.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.default_mesh_options = pcc.gmm.MeshOptions(
            deviation_tolerance=DEFAULT_DEVIATION_TOLERANCE
        )

    @property
    def non_geometric_nodes(self) -> list[NonGeometricNode]:
        """Thermal nodes with no geometry, held beside the scene tree.

        The conduction build (``build_tmm_from_gmm``) adds each one to the
        network with its capacity and position and no area.
        """
        # Kept in the instance dict and created on first use, so the list is
        # there however the model was constructed.
        nodes: list[NonGeometricNode] = self.__dict__.setdefault("_non_geometric_nodes", [])
        return nodes

    @property
    def edge_interfaces(self) -> list[EdgeInterface]:
        """Fused joints between shells along a shared edge.

        The conduction build (``build_tmm_from_gmm``) adds one conductor per
        pair of edge cells whose edge segments overlap.
        """
        joints: list[EdgeInterface] = self.__dict__.setdefault("_edge_interfaces", [])
        return joints

    @property
    def lumped_solids(self) -> list[LumpedSolid]:
        """The volume nodes of lumped solids, with the conductors of their nodes.

        Their surface nodes are shells in the scene; the conduction build
        (``build_tmm_from_gmm``) adds the volume nodes and the conductors.
        """
        solids: list[LumpedSolid] = self.__dict__.setdefault("_lumped_solids", [])
        return solids

    @property
    def through_thickness(self) -> dict[str, ThroughThickness]:
        """How shells join their two sides through the thickness, by shell name.

        The conduction build (``build_tmm_from_gmm``) applies each setting
        after the core build, which joins the sides of a face pair only when
        both conduct; a shell with no setting keeps that.
        """
        settings: dict[str, ThroughThickness] = self.__dict__.setdefault("_through_thickness", {})
        return settings

    @property
    def temperature_tables(self) -> dict[str, tuple[tuple[float, ...], tuple[float, ...]]]:
        """Tables of a property against the temperature, by name, as (T [K], value).

        A bulk material names one in ``conductivity_table`` or
        ``specific_heat_table``; the conduction build (``build_tmm_from_gmm``)
        gives each to the model's parameters, linear inside and held at its end
        values outside, unless the parameters already hold a table of that name.
        """
        tables: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = self.__dict__.setdefault(
            "_temperature_tables", {}
        )
        return tables

    # ── import / export ───────────────────────────────────────────────────
    @property
    def io(self) -> GeometryIo:
        """Geometry import and export for this model, e.g. ``model.io.read_esatan_erg(...)``."""
        # Built per access rather than cached: the accessor is a thin handle,
        # and an attribute set in __init__ would not survive the round trip
        # through the C++ base when the model is reached from a ThermalModel.
        return GeometryIo(self)

    # ── mesh visualization ────────────────────────────────────────────────
    def to_polydata(self, *, emissivity: bool = False, both_sides: bool = False) -> pv.PolyData:
        """Return a :class:`pyvista.PolyData` of the world mesh.

        With ``emissivity=True`` an extra per-face ``emissivity`` cell array is
        attached (IR emissivity of the ThermalMesh side each face belongs to;
        ``nan`` where unknown).

        With ``both_sides=True`` each triangle is emitted once per ThermalMesh
        side (see :func:`pycanha.plot.polydata.to_polydata`), so side-2 faces get their
        own cells instead of the geometry describing side 1 alone.
        """
        poly = polydata.to_polydata(self, both_sides=both_sides)
        if emissivity:
            poly.cell_data["emissivity"] = self._face_emissivity(poly)
        return poly

    def plot(
        self,
        *,
        scalars: str | None = "face_id",
        show_edges: bool = True,
        off_screen: bool = False,
        both_sides: bool = True,
        pick: bool = True,
        **kwargs: Any,
    ) -> pv.Plotter:
        """Render the world mesh with pyvista.

        ``scalars`` selects the coloring:

        * ``"face_id"`` (default) - a distinct color per face (categorical).
        * ``"item"`` - a distinct color per geometry item (categorical).
        * ``"node_number"`` - a distinct color per tmm node (categorical); node
          numbers are labels, not a magnitude, so they are not put on a colormap.
        * ``"emissivity"`` - a continuous scale with colorbar.
        * ``None`` - a single flat color.

        ``both_sides`` (default) gives each ThermalMesh side its own cells, so
        the back of a surface shows the side-2 node / material instead of
        repeating side 1; backface culling then reveals whichever side faces the
        camera. Pass ``both_sides=False`` for the raw single-sided mesh.

        Categorical colorings render unshaded so the same category always reads
        as the same color; pass ``lighting=True`` to restore the shading.
        Pass ``show_edges=False`` to hide the triangular mesh edges.

        ``pick`` (default) makes right-clicking a face print its properties -
        face, side, node, item, optical material and color - to the console;
        pass ``pick=False`` to leave the mouse buttons alone.
        """
        poly = self.to_polydata(emissivity=scalars == "emissivity", both_sides=both_sides)
        if both_sides:
            kwargs.setdefault("backface_culling", True)
        if scalars in ("face_id", "item", "node_number"):
            face_ids = np.asarray(poly.cell_data["face_id"])
            if scalars == "face_id":
                ids = face_ids
            elif scalars == "item":
                # Geometry ids, resolved through the mesh's primitive ranges: two
                # items that share node numbers are still two items.
                ids = face_items(self.mesh)[face_ids.astype(np.intp)]
            else:
                ids = np.asarray(poly.cell_data["node_number"])
            # Node numbers (100, 200, 300...) and geometry ids are sparse and would
            # collide modulo the palette size, so rank them densely first.
            name = polydata.colorize_categorical(poly, ids, rank=scalars != "face_id")
            return render(
                poly,
                scalars=name,
                rgb=True,
                show_edges=show_edges,
                off_screen=off_screen,
                pick=pick,
                pick_source=self,
                **kwargs,
            )
        return render(
            poly,
            scalars=scalars,
            show_edges=show_edges,
            off_screen=off_screen,
            pick=pick,
            pick_source=self,
            **kwargs,
        )

    def explore(self) -> Any:
        """Open the interactive viewer on this model and block until it closes.

        A desktop window with the geometry tree, hide / show, switchable
        coloring and a property pane - the same model :meth:`plot` renders in
        one fixed way. Returns the window, so a script can read back what was
        selected. See :func:`pycanha.plot.explore`.
        """
        # Imported here rather than at module scope: this module is what every
        # `model.plot()` goes through, and the viewer pulls in the Qt widgets.
        return import_module("pycanha.plot.window").explore(self)

    def plot_node_range(
        self,
        lo: int,
        hi: int,
        *,
        color: str = "green",
        other_color: str = "lightgray",
        show_edges: bool = True,
        off_screen: bool = False,
        both_sides: bool = True,
        pick: bool = True,
        **kwargs: Any,
    ) -> pv.Plotter:
        """Highlight faces whose tmm node number lies in ``[lo, hi]``.

        In-range faces are drawn in ``color``, the rest in ``other_color``.
        ``both_sides`` (default) resolves each ThermalMesh side separately, so a
        node on the far side of a surface is highlighted where it actually is.

        ``pick`` (default) makes right-clicking a face print its properties to
        the console; pass ``pick=False`` to leave the mouse buttons alone.
        """
        poly = polydata.to_polydata(self, both_sides=both_sides)
        if both_sides:
            kwargs.setdefault("backface_culling", True)
        node_numbers = np.asarray(poly.cell_data["node_number"])
        in_range = ((node_numbers >= lo) & (node_numbers <= hi)).astype(np.float64)

        plotter = pv.Plotter(off_screen=off_screen)
        plotter.add_mesh(
            poly,
            scalars=in_range,
            cmap=[other_color, color],
            clim=[0, 1],
            show_scalar_bar=False,
            show_edges=show_edges,
            **kwargs,
        )
        if pick:
            picking.enable_face_picking(plotter, poly, self.mesh, model=self)
        plotter.show()
        return plotter

    def plot_node_data(
        self,
        data: Mapping[int, float],
        *,
        name: str = "value",
        show_edges: bool = True,
        off_screen: bool = False,
        both_sides: bool = True,
        pick: bool = True,
        **kwargs: Any,
    ) -> pv.Plotter:
        """Color the geometry by a ``{node number: value}`` mapping.

        Any per-node result - temperatures, heat loads, whatever the caller has -
        is drawn on a continuous color scale with a colorbar. Faces whose node is
        absent from ``data`` are drawn in pyvista's ``nan_color``.

        ``name`` labels the colorbar (and the underlying cell array). Extra
        keyword arguments go to ``add_mesh``, so ``cmap``, ``clim``, ``below_color``
        and friends work as usual.
        """
        return self._plot_mapped(
            polydata.map_node_data,
            data,
            name=name,
            show_edges=show_edges,
            off_screen=off_screen,
            both_sides=both_sides,
            pick=pick,
            **kwargs,
        )

    def plot_face_data(
        self,
        data: Mapping[int, float],
        *,
        name: str = "value",
        show_edges: bool = True,
        off_screen: bool = False,
        both_sides: bool = True,
        pick: bool = True,
        **kwargs: Any,
    ) -> pv.Plotter:
        """Color the geometry by a ``{face: value}`` mapping.

        Like :meth:`plot_node_data`, but keyed by face rather than node, so
        the two faces of a pair can show different values (side 1 faces are even,
        side 2 odd). Face numbers are what :meth:`plot` shows as ``"face_id"`` and
        what a pick reports.
        """
        return self._plot_mapped(
            polydata.map_face_data,
            data,
            name=name,
            show_edges=show_edges,
            off_screen=off_screen,
            both_sides=both_sides,
            pick=pick,
            **kwargs,
        )

    def _plot_mapped(
        self,
        mapper: Callable[[pv.PolyData, Mapping[int, float]], npt.NDArray[np.float64]],
        data: Mapping[int, float],
        *,
        name: str,
        show_edges: bool,
        off_screen: bool,
        both_sides: bool,
        pick: bool,
        **kwargs: Any,
    ) -> pv.Plotter:
        """Attach a mapped value array as cell data and render it with a colorbar."""
        poly = polydata.to_polydata(self, both_sides=both_sides)
        poly.cell_data[name] = mapper(poly, data)
        if both_sides:
            kwargs.setdefault("backface_culling", True)
        return render(
            poly,
            scalars=name,
            show_edges=show_edges,
            off_screen=off_screen,
            pick=pick,
            pick_source=self,
            **kwargs,
        )

    def plot_node_series(
        self,
        values: npt.ArrayLike,
        nodes: npt.ArrayLike,
        times: npt.ArrayLike,
        **kwargs: Any,
    ) -> pv.Plotter:
        """Scrub a transient ``{node: value}`` result with a time slider.

        ``values`` is a ``(len(times), len(nodes))`` array, ``nodes`` gives the
        node number of each column and ``times`` the instant of each row. Drag
        the slider to move through time; the color scale is fixed over the whole
        series so the frames stay comparable, and the current time is drawn in
        the corner.

        See :meth:`plot_data_series` for the remaining keyword arguments.
        """
        return self.plot_data_series(values, nodes, times, key="node_number", **kwargs)

    def plot_face_series(
        self,
        values: npt.ArrayLike,
        faces: npt.ArrayLike,
        times: npt.ArrayLike,
        **kwargs: Any,
    ) -> pv.Plotter:
        """Scrub a transient ``{face: value}`` result with a time slider.

        Like :meth:`plot_node_series`, but the columns of ``values`` are face
        faces rather than nodes (side 1 faces are even, side 2 odd).
        """
        return self.plot_data_series(values, faces, times, key="face_id", **kwargs)

    def plot_data_series(
        self,
        values: npt.ArrayLike,
        keys: npt.ArrayLike,
        times: npt.ArrayLike,
        *,
        key: str = "node_number",
        name: str = "value",
        time_format: str = "t = {time:g}",
        clim: tuple[float, float] | None = None,
        show_edges: bool = True,
        off_screen: bool = False,
        both_sides: bool = True,
        pick: bool = True,
        **kwargs: Any,
    ) -> pv.Plotter:
        """Render a time series of per-cell values behind a time slider.

        ``key`` selects what the columns of ``values`` are keyed by - the
        ``"node_number"`` or ``"face_id"`` cell array. ``time_format`` is a
        format string receiving ``time``. ``clim`` defaults to the range over the
        *whole* series; pass an explicit pair to override it. Remaining keyword
        arguments go to ``add_mesh``.

        Off-screen there is nothing to drag, so the first frame is rendered
        without a slider.
        """
        series = np.asarray(values, dtype=np.float64)
        instants = np.asarray(times, dtype=np.float64)
        key_array = np.asarray(keys)
        if series.ndim != 2:
            msg = f"values must be 2-dimensional (times x keys), got {series.ndim} dimensions"
            raise ValueError(msg)
        if series.shape != (instants.size, key_array.size):
            msg = (
                f"values has shape {series.shape}, expected "
                f"({instants.size}, {key_array.size}) from len(times) x len(keys)"
            )
            raise ValueError(msg)

        poly = polydata.to_polydata(self, both_sides=both_sides)
        column, known = polydata.cell_columns(poly, key_array, key)

        def frame(index: int) -> npt.NDArray[np.float64]:
            # Cells without a column index at whatever `column` holds for them,
            # so the mask is what actually keeps their value out.
            return np.where(known, series[index][column], np.nan)

        if clim is None and np.any(np.isfinite(series)):
            clim = (float(np.nanmin(series)), float(np.nanmax(series)))
        if both_sides:
            kwargs.setdefault("backface_culling", True)

        poly.cell_data[name] = frame(0)
        plotter = pv.Plotter(off_screen=off_screen)
        plotter.add_mesh(poly, scalars=name, clim=clim, show_edges=show_edges, **kwargs)
        plotter.add_text(time_format.format(time=instants[0]), name=_TIME_LABEL)

        if not off_screen and instants.size > 1:
            # Write through the existing VTK array rather than replacing it, so
            # the mapper keeps pointing at the scalars it was handed.
            scalars = np.asarray(poly.cell_data[name])

            def _scrub(value: float) -> None:
                index = int(np.argmin(np.abs(instants - value)))
                scalars[:] = frame(index)
                poly.Modified()
                plotter.add_text(time_format.format(time=instants[index]), name=_TIME_LABEL)

            # The Plotter method of this name is a functools.wraps forwarder that
            # loses its bound signature; the widget component is the real one.
            plotter.widgets.add_slider_widget(
                _scrub,
                rng=(float(instants[0]), float(instants[-1])),
                value=float(instants[0]),
                title="time",
                interaction_event="always",
                fmt="%.4g",
            )
        if pick:
            picking.enable_face_picking(plotter, poly, self.mesh, model=self)
        plotter.show()
        return plotter

    # ── raytracer scene assembly ──────────────────────────────────────────
    def mesh_parts(self, split: Sequence[str] = ()) -> list[pcc.radiative.ScenePart]:
        """Split the world mesh into rigid ``ScenePart`` pieces for the raytracer.

        Each name in ``split`` becomes its own part (that geometry's subtree, in
        its local frame); everything else forms a single remainder part in the
        world frame. Face ids stay global across parts, so results index back
        into the full mesh. The parts feed :class:`pycanha_core.radiative.RadiativeScene`.
        """
        return super().mesh_parts(list(split))

    def subdivide_single_node_items(
        self, cells: int, items: Iterable[str] | None = None
    ) -> list[str]:
        """Cut each face of the single-node items in ``cells`` x ``cells`` faces on its node.

        An item whose mesh puts all the faces of each side on one node
        (:func:`~pycanha.gmm.thermalmesh.is_single_node`) gets every interval
        of its cut vectors cut in ``cells`` equal parts, all the new faces on
        the node the item had. The nodes, their areas and the optics stay as
        they were; only the faces get smaller.

        It is for radiation: an exchange result spreads the light a face
        reflects diffusely, or emits, evenly over the face, so a large face
        partly in shade (a solar panel, a sun shield) sends its reflected
        sunlight from where it is lit only once it is cut finer
        (``SolarDiffuse.Tally`` with ``absorb_diffuse_sources``). A model
        whose conduction is computed from its faces conducts differently once
        refined: refine the model the radiative scene is built from.

        ``items``: the names of the items to refine (each must exist and be a
        single-node item); all single-node items when ``None``. Returns the
        names of the items refined.
        """
        wanted = None if items is None else set(items)
        refined = []
        for geometry in self.children_recursive():
            if not isinstance(geometry, pcc.gmm.GeometryItem):
                continue
            if wanted is not None and geometry.name not in wanted:
                continue
            mesh = geometry.thermal_mesh
            if not is_single_node(mesh):
                if wanted is not None:
                    msg = f"item {geometry.name!r} carries more than one node on a side"
                    raise ValueError(msg)
                continue
            geometry.thermal_mesh = subdivide(mesh, cells)
            refined.append(geometry.name)
        if wanted is not None and len(refined) != len(wanted):
            missing = sorted(wanted - set(refined))
            msg = f"no geometry item named {missing}"
            raise ValueError(msg)
        return refined

    def material_table(self) -> pcc.radiative.MaterialTable:
        """Build the per-face ``MaterialTable`` from the ThermalMesh data.

        Collects each face's optical material and radiative activity (from
        the per-side ThermalMesh optical properties and
        ``radiative_active_side``) into the table the raytracer consumes
        alongside :meth:`mesh_parts`.  A side that conducts but does not radiate
        counts as inactive here.
        """
        return super().material_table()

    def _face_emissivity(self, poly: pv.PolyData) -> npt.NDArray[np.float64]:
        """Per-face IR emissivity aligned with ``poly`` cells (``nan`` if unknown)."""
        emissivity = properties.optical_properties(self)[:, 0]
        return emissivity[np.asarray(poly.cell_data["face_id"]).astype(np.intp)]

    # ── scene hierarchy ───────────────────────────────────────────────────
    def format_tree(self) -> str:
        """Return an ASCII rendering of the scene hierarchy.

        Shows every group / cut-group / item, with each item's primitive type,
        mesh subdivision and referenced tmm node range.
        """
        lines = [f"GeometryModel '{self.name or '<unnamed>'}'"]
        children = list(self.children)
        for idx, child in enumerate(children):
            lines.extend(_format_geometry(child, "", idx == len(children) - 1))
        return "\n".join(lines)

    def print_tree(self) -> None:
        """Print :meth:`format_tree` to stdout."""
        print(self.format_tree())
