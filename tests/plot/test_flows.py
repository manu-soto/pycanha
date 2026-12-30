"""The heat between groups of nodes in the viewer: anchors, arrows, table and window."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidgetItem, QWidget

import pycanha as pc
import pycanha.tmm as pm
from pycanha import flows as heat
from pycanha import gmm
from pycanha.plot import flows
from pycanha.plot.panels.flow_panel import FlowPanel
from pycanha.plot.results import RESULT_KEY
from pycanha.plot.scene import Scene
from pycanha.plot.state import Change, FlowDisplay, ViewState
from pycanha.plot.window import (
    FLOW_ARROWS,
    FLOW_GROUPS,
    FLOW_LABELS,
    FLOW_OPACITY,
    MESH_ACTOR,
    ViewerWindow,
)

from .offscreen import OffscreenView, skip_without_a_renderer

if TYPE_CHECKING:
    from collections.abc import Iterator

GROUPS: dict[str, str | int] = {"Lower": 1, "Upper": "2-3", "Space": 99}


def _item(name: str, height: float, node: int, step: int = 0) -> gmm.GeometryItem:
    """A 3 by 1 rectangle of three faces, on both sides of which are the same nodes."""
    mesh = gmm.ThermalMesh([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], [0.0, 1.0])
    mesh.node1_start = mesh.node2_start = node
    mesh.node1_step = mesh.node2_step = step
    corners = (0, 0, height), (3, 0, height), (0, 1, height)
    return gmm.GeometryItem(name, gmm.Rectangle(*corners), mesh)


@pytest.fixture
def model() -> pc.ThermalModel:
    """Two parallel plates, of node 1 and of nodes 2 to 4, and space; the lower one is hot."""
    tm = pc.ThermalModel("plates")
    tm.gmm.add(_item("lower", 0.0, 1))
    tm.gmm.add(_item("upper", 2.0, 2, step=1))
    for number, temperature in ((1, 310.0), (2, 300.0), (3, 300.0), (4, 300.0), (99, 3.0)):
        node = pm.Node(number)
        if number == 99:
            node.type = pm.NodeType.BOUNDARY
        node.T = temperature
        node.capacity = 1e5 if number == 1 else 100.0
        tm.tmm.add_node(node)
    tm.tmm.conductive_couplings.add_coupling(1, 2, 0.5)
    tm.tmm.radiative_couplings.add_coupling(1, 3, 0.1)
    tm.tmm.radiative_couplings.add_coupling(3, 99, 0.2)
    return tm


def solved(tm: pc.ThermalModel) -> pm.DataModel:
    solver = tm.solvers.transient.crank_nicolson
    solver.output_name = "run"
    solver.set_simulation_time(0.0, 100.0, 5.0, 50.0)
    solver.initialize()
    solver.solve()
    return solver.output_model


@pytest.fixture
def window(model: pc.ThermalModel, qtbot: object) -> Iterator[ViewerWindow]:
    del qtbot
    solved(model)
    viewer = ViewerWindow(model.gmm, view=QWidget(), thermal_model=model, groups=GROUPS)
    yield viewer
    viewer.close()


def show(window: ViewerWindow, **knobs: object) -> None:
    window.state.flows = replace(window.state.flows, shown=True, **knobs)  # type: ignore[arg-type]


# -- where they are drawn ----------------------------------------------------------
def test_the_groups_as_a_coloring(model: pc.ThermalModel) -> None:
    network = heat.GroupedNetwork(model, GROUPS)
    prop = flows.group_property(network, Scene(model.gmm))
    assert prop.categories == {0: "Lower", 1: "Upper", 2: "Space", 3: "rest"}
    # Faces by pairs: three of node 1, then those of nodes 2, 3 and 4.
    assert prop.values.tolist() == [0] * 6 + [1] * 4 + [3] * 2


def test_an_arrow_ends_on_a_face_of_its_group(model: pc.ThermalModel) -> None:
    network = heat.GroupedNetwork(model, GROUPS)
    scene = Scene(model.gmm)
    places = flows.anchors(scene, flows.group_property(network, scene).values, 4)
    np.testing.assert_allclose(places[0], [1.5, 0.5, 0.0], atol=1e-6)
    # The middle of nodes 2 and 3 is where they meet: one of the two faces is taken.
    assert places[1].tolist() in ([0.5, 0.5, 2.0], [1.5, 0.5, 2.0])
    np.testing.assert_allclose(places[3], [2.5, 0.5, 2.0], atol=1e-6)
    # Space has no face: over the model, where the camera frames it, and not right above
    # its middle, or its arrow would be a point when seen from there.
    middle, size = flows.model_size(scene)
    assert size == pytest.approx(np.sqrt(3.0**2 + 1.0 + 2.0**2))
    away = places[2] - middle
    assert np.linalg.norm(away) == pytest.approx(size / 2.0)
    assert away[2] > 0.9 * size / 2.0
    assert np.linalg.norm(away[:2]) > 0.15 * size


def test_the_two_sides_of_a_panel_are_drawn_apart() -> None:
    tm = pc.ThermalModel("panel")
    mesh = gmm.ThermalMesh()
    mesh.node1_start, mesh.node2_start = 1, 2
    corners = (0, 0, 0), (3, 0, 0), (0, 4, 0)
    tm.gmm.add(gmm.GeometryItem("panel", gmm.Rectangle(*corners), mesh))
    ball = gmm.ThermalMesh()  # A single face all the way round, which looks nowhere.
    ball.node1_start, ball.node2_start = 3, 4
    sphere = gmm.Sphere((10, 0, 0), (10, 0, 1), (11, 0, 0), 1.0, -1.0, 1.0, 0.0, 2.0 * np.pi)
    tm.gmm.add(gmm.GeometryItem("ball", sphere, ball))
    scene = Scene(tm.gmm)
    size = flows.model_size(scene)[1]
    places = flows.anchors(scene, scene.face_nodes - 1, 4)
    # Each on its own side: that of the first one is the one its normal looks out of.
    np.testing.assert_allclose(places[0], [1.5, 2.0, 0.06 * size], atol=1e-6)
    np.testing.assert_allclose(places[1], [1.5, 2.0, -0.06 * size], atol=1e-6)
    np.testing.assert_allclose(places[2:].mean(axis=0), [10.0, 0.0, 0.0], atol=1e-6)
    assert np.linalg.norm(places[2] - places[3]) == pytest.approx(0.12 * size)
    swapped = flows.anchors(scene, np.array([1, 0, -1, -1]), 2)
    np.testing.assert_allclose(swapped[::-1], places[:2], atol=1e-6)


def test_the_groups_without_geometry_are_apart(model: pc.ThermalModel) -> None:
    scene = Scene(model.gmm)
    nowhere = np.full(12, -1)
    middle, size = flows.model_size(scene)
    for count in (1, 2, 5, 40):
        places = flows.anchors(scene, nowhere, count)
        radii = np.linalg.norm(places - middle, axis=1)
        np.testing.assert_allclose(radii, size / 2.0)
        assert len(np.unique(places.round(6), axis=0)) == count


def test_the_arrows_go_the_way_the_heat_goes(model: pc.ThermalModel) -> None:
    table = heat.evaluate(model, {"Upper": "2-3", "Lower": 1, "Space": 99}, rest=None)
    places = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 9.0]])
    (space, lower) = flows.arrows(table, places)
    assert (space.first, space.second) == ("Upper", "Space")
    # The table has it from the upper to the lower one, and negative.
    assert (lower.first, lower.second) == ("Lower", "Upper")
    assert lower.watts == pytest.approx(-table["Upper", "Lower"].total)
    assert lower.label_point.tolist() == [0.0, 0.0, 1.0]
    (only,) = flows.arrows(table, places, kind="conductive")
    assert only.watts == pytest.approx(5.0)
    assert only.label == "5 W"
    (chosen,) = flows.arrows(table, places, pairs={("Upper", "Lower")})
    assert chosen.first == "Lower"
    assert flows.arrows(table, places, kind="one_way") == []


def test_only_the_largest_are_drawn_unless_chosen() -> None:
    names = tuple(f"g{i}" for i in range(20))
    rows = tuple(heat.Flow("g0", name, GL=1.0, conductive=float(i)) for i, name in enumerate(names))
    table = heat.FlowTable(names, rows[1:], None, (), np.empty((1, 19, 3)))
    places = np.arange(60.0).reshape(20, 3)
    drawn = flows.arrows(table, places)
    assert [arrow.watts for arrow in drawn] == [float(19 - i) for i in range(flows.MOST_ARROWS)]
    assert [one.second for one in flows.arrows(table, places, pairs={("g0", "g1")})] == ["g1"]


def test_flows_chosen_in_another_case_give_way_to_the_largest(model: pc.ThermalModel) -> None:
    table = heat.evaluate(model, GROUPS, rest=None)
    places = np.arange(9.0).reshape(3, 3)
    every = [arrow.watts for arrow in flows.arrows(table, places)]
    assert len(every) == 2
    drawn = flows.arrows(table, places, pairs={("Lower", "Space")})
    assert [arrow.watts for arrow in drawn] == every


def test_the_flows_of_a_pair_both_ways_go_side_by_side(model: pc.ThermalModel) -> None:
    model.tmm.one_way_couplings.add_coupling(1, 2, 2.0)
    model.tmm.one_way_couplings.add_coupling(2, 1, 3.0)
    table = heat.evaluate(model, {"Lower": 1, "Upper": "2-3"}, rest=None)
    places = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    one, other = flows.arrows(table, places)
    # Both go from the hot group to the cold one, 0.2 apart, with their labels apart too.
    assert [arrow.first for arrow in (one, other)] == ["Lower", "Lower"]
    assert np.linalg.norm(one.start - other.start) == pytest.approx(0.2)
    np.testing.assert_allclose(one.end - one.start, other.end - other.start)
    assert abs(one.label_point[2] - other.label_point[2]) == pytest.approx(0.6)
    # And so when they go opposite ways.
    model.tmm.nodes.set_T(2, 320.0)
    model.tmm.nodes.set_T(3, 250.0)
    table = heat.evaluate(model, {"Lower": 1, "Upper": "2-3"}, rest=None)
    one, other = flows.arrows(table, places)
    assert one.first != other.first
    assert np.linalg.norm(one.start - other.end) == pytest.approx(0.2)
    assert abs(one.label_point[2] - other.label_point[2]) == pytest.approx(0.6)


def test_the_width_of_an_arrow_is_its_heat() -> None:
    ends = np.zeros(3), np.array([10.0, 0.0, 0.0])
    large, small = (flows.Arrow("a", "b", *ends, watts) for watts in (100.0, 1.0))
    polys = [flows.arrow_polydata([large, one], 10.0) for one in (large, small)]
    assert polys[0].n_cells == polys[1].n_cells
    for poly in polys:
        assert poly.bounds.x_min == pytest.approx(0.0, abs=1e-6)
        assert poly.bounds.x_max == pytest.approx(10.0, abs=1e-6)
    half = polys[1].n_points // 2
    widths = [np.abs(polys[1].points[part, 1]).max() for part in (slice(half), slice(half, None))]
    assert widths[1] < widths[0] / 2.0
    assert flows.arrow_polydata([], 10.0).n_cells == 0


# -- the table ---------------------------------------------------------------------
def test_the_panel_shows_the_flows_and_chooses_which_to_draw(
    model: pc.ThermalModel, qtbot: object
) -> None:
    del qtbot
    model.tmm.one_way_couplings.add_coupling(4, 1, 0.3)
    state = ViewState()
    panel = FlowPanel(state)
    table = panel.table
    panel.set_table(heat.evaluate(model, GROUPS))

    def cell(row: int, column: int) -> QTableWidgetItem:
        item = table.item(row, column)
        assert item is not None
        return item

    def texts(row: int) -> list[str]:
        return [cell(row, column).text() for column in range(table.columnCount())]

    assert [texts(row)[:2] for row in range(table.rowCount())] == [
        ["Lower", "Upper"],
        ["Upper", "Space"],
        ["rest", "Lower"],
    ]
    assert texts(0)[2:8] == ["0.5", "0.1", "-", "5", "6.437", "-"]
    assert texts(2)[2:] == ["-", "-", "0.3", "-", "-", "-3", "-3"]
    assert not table.isColumnHidden(4)

    table.selectRow(1)
    assert state.flows.pairs == {("Upper", "Space")}
    panel.kind_combo.setCurrentIndex(panel.kind_combo.findData("radiative"))
    assert state.flows == FlowDisplay(kind="radiative", pairs=frozenset({("Upper", "Space")}))

    # By value and not by text, and the chosen row goes on being so.
    table.sortItems(8, Qt.SortOrder.DescendingOrder)
    totals = [float(texts(row)[8]) for row in range(3)]
    assert totals == sorted(totals, reverse=True)
    panel.set_table(heat.evaluate(model, GROUPS))
    assert [texts(row)[:2] for row in range(3) if cell(row, 0).isSelected()] == [["Upper", "Space"]]
    state.flows = FlowDisplay()
    assert panel.kind_combo.currentData() == "total"
    assert table.selectedItems() == []

    # Where the conductors come from, when it is not the results.
    solved(model)
    panel.set_table(heat.evaluate(model, GROUPS, "run"))
    assert panel.message.text().startswith("GL, GR and GF as the model has them now")

    # A node that is not a number has a place in the order, and the others keep theirs.
    model.tmm.nodes.set_T(99, float("nan"))
    panel.set_table(heat.evaluate(model, GROUPS))
    table.sortItems(8, Qt.SortOrder.AscendingOrder)
    totals = [float(texts(row)[8]) for row in range(3)]
    assert np.isnan(totals[0])
    assert totals[1] < 0.0 < totals[2]

    panel.set_table(None, "No flows: because")
    assert (table.rowCount(), panel.message.text()) == (0, "No flows: because")


# -- the window --------------------------------------------------------------------
def test_the_flows_open_with_the_toolbar_and_close_with_a_reset(window: ViewerWindow) -> None:
    assert window.flow_dock.isHidden()
    assert window.flow_arrows() == []
    assert not window.time_panel.isEnabled()
    assert window.coloring().opacity == 1.0

    window.toolbar.flows_action.trigger()
    assert not window.flow_dock.isHidden()
    assert window.time_panel.isEnabled()
    assert window.coloring().opacity == FLOW_OPACITY
    assert window.flow_panel.table.rowCount() == 2
    assert [arrow.second for arrow in window.flow_arrows()] == ["Space", "Upper"]

    show(window, kind="conductive")
    assert [arrow.second for arrow in window.flow_arrows()] == ["Upper"]

    window.reset_view()
    assert window.flow_dock.isHidden()
    assert not window.toolbar.flows_action.isChecked()
    assert window.flow_arrows() == []


def test_the_flows_are_those_of_the_case_and_the_instant(window: ViewerWindow) -> None:
    show(window)
    history = heat.evaluate(window.thermal_model, GROUPS, "run").history("Lower", "Upper")
    now = heat.evaluate(window.thermal_model, GROUPS)["Lower", "Upper"].total

    def drawn() -> float:
        return next(arrow.watts for arrow in window.flow_arrows() if arrow.first == "Lower")

    assert drawn() == pytest.approx(now)
    window.time_panel.case_combo.setCurrentIndex(1)
    for step in range(3):
        window.time_panel.slider.setValue(step)
        assert drawn() == pytest.approx(history[step])
    # It does not take the coloring from the result.
    assert window.state.color_by != RESULT_KEY


def test_a_case_that_has_no_flows_says_why(model: pc.ThermalModel, qtbot: object) -> None:
    del qtbot
    other = pm.DataModel([1, 2])
    other.T.resize(1, 2)
    other.T.values[:] = 300.0
    model.tmm.thermal_data.models.add_model("other", other)
    window = ViewerWindow(model.gmm, view=QWidget(), thermal_model=model)
    try:
        show(window)
        assert window.flow_panel.table.rowCount() == 2
        window.time_panel.case_combo.setCurrentIndex(1)
        assert window.flow_panel.table.rowCount() == 0
        assert "it has no node 3" in window.flow_panel.message.text()
        assert window.flow_arrows() == []
    finally:
        window.close()


def test_a_case_without_results_does_not_show_those_of_another(
    model: pc.ThermalModel, qtbot: object
) -> None:
    del qtbot
    model.tmm.thermal_data.models.add_model("aborted", pm.DataModel([1, 2, 3, 4, 99]))
    window = ViewerWindow(model.gmm, view=QWidget(), thermal_model=model)
    try:
        show(window)
        assert len(window.flow_arrows()) == 2
        window.time_panel.case_combo.setCurrentIndex(1)
        assert window.flow_arrows() == []
        assert window.flow_panel.message.text() == "No flows: this case has no results"
    finally:
        window.close()


def test_two_instants_at_the_same_time_have_their_own_flows(
    model: pc.ThermalModel, qtbot: object
) -> None:
    del qtbot
    data = pm.DataModel([1, 2, 3, 4, 99])
    data.T.resize(3, 5)
    data.T.times[:] = [0.0, 0.0, 10.0]
    data.T.values[:] = 300.0
    data.T.values[1, 0] = 400.0
    model.tmm.thermal_data.models.add_model("twice", data)
    window = ViewerWindow(model.gmm, view=QWidget(), thermal_model=model, groups=GROUPS)
    try:
        show(window, kind="conductive")
        window.time_panel.case_combo.setCurrentIndex(1)
        assert window.flow_arrows() == []
        window.time_panel.slider.setValue(1)
        assert [arrow.watts for arrow in window.flow_arrows()] == pytest.approx([50.0])
    finally:
        window.close()


def test_the_animation_stops_with_what_it_moves(window: ViewerWindow) -> None:
    show(window)
    window.time_panel.case_combo.setCurrentIndex(1)
    window.time_panel.play()
    assert window.time_panel.timer.isActive()
    window.state.flows = FlowDisplay()
    assert not window.time_panel.timer.isActive()
    assert not window.time_panel.isEnabled()


def test_the_results_of_a_file_open_without_a_network(
    model: pc.ThermalModel, qtbot: object
) -> None:
    del qtbot
    alone = pc.ThermalModel("geometry and a file")
    alone.gmm.add(_item("lower", 0.0, 1))
    alone.tmm.thermal_data.models.add_model("file", solved(model))
    window = ViewerWindow(alone.gmm, view=QWidget(), thermal_model=alone)
    try:
        assert window.has_results
        assert not window.toolbar.flows_action.isEnabled()
        assert flows.GROUP_KEY not in window.properties
    finally:
        window.close()


def test_without_groups_they_are_the_parts_of_the_model(
    model: pc.ThermalModel, qtbot: object
) -> None:
    del qtbot
    window = ViewerWindow(model.gmm, view=QWidget(), thermal_model=model)
    try:
        assert window.network is not None
        assert window.network.names == ("lower", "upper", "node 99")
        window.state.color_by = flows.GROUP_KEY
        assert window.coloring().rgb
    finally:
        window.close()


def test_a_geometry_without_nodes_has_no_flows(model: pc.ThermalModel, qtbot: object) -> None:
    del qtbot
    window = ViewerWindow(model.gmm, view=QWidget())
    try:
        assert not window.toolbar.flows_action.isEnabled()
        assert flows.GROUP_KEY not in window.properties
        show(window)
        assert window.flow_dock.isHidden()
        assert window.coloring().opacity == 1.0
    finally:
        window.close()
    with pytest.raises(ValueError, match="need a ThermalModel with nodes"):
        ViewerWindow(model.gmm, view=QWidget(), groups=GROUPS)


def test_the_flows_reach_the_renderer_and_leave_it(model: pc.ThermalModel, qtbot: object) -> None:
    del qtbot
    skip_without_a_renderer()
    view = OffscreenView()
    window = ViewerWindow(model.gmm, view=view, thermal_model=model, groups=GROUPS)
    names = {FLOW_ARROWS, f"{FLOW_LABELS}-labels", f"{FLOW_GROUPS}-labels"}
    try:
        assert not names & set(window.plotter.renderer.actors)
        camera = window.plotter.camera.position
        show(window)
        actors = window.plotter.renderer.actors
        assert names <= set(actors)
        assert actors[MESH_ACTOR].prop.opacity == pytest.approx(FLOW_OPACITY)
        assert window.plotter.camera.position == camera
        # Every number is there, also where they cover each other.
        for name in names - {FLOW_ARROWS}:
            assert actors[name].GetMapper().GetPlaceAllLabels()
        # Space is above the geometry, and is not cut away when seen from there.
        window.plotter.camera.position = (1.5, 0.5, 9.0)
        window.plotter.camera.focal_point = (1.5, 0.5, 0.0)
        window.tighten_clipping_range()
        near, _ = window.plotter.camera.clipping_range
        assert near < 9.0 - window._anchors[2][2] - flows.WIDEST * flows.model_size(window.scene)[1]
        window.state.flows = FlowDisplay()
        actors = window.plotter.renderer.actors
        assert not names & set(actors)
        assert actors[MESH_ACTOR].prop.opacity == pytest.approx(1.0)
    finally:
        window.close()
        view.close()


def test_the_state_tells_of_the_flows_once() -> None:
    state = ViewState()
    said: list[Change] = []
    state.subscribe(said.append)
    state.flows = FlowDisplay(shown=True)
    state.flows = FlowDisplay(shown=True)
    assert said == [Change.FLOWS]
