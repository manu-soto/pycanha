"""The network and the results of a model as CSV files, and with its geometry for ParaView."""

from __future__ import annotations

import csv
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import pyvista as pv
from vtkmodules.vtkCommonExecutionModel import vtkStreamingDemandDrivenPipeline
from vtkmodules.vtkIOHDF import vtkHDFReader

import pycanha as pc
import pycanha.tmm as pm
from pycanha import gmm

from .. import submodels

if TYPE_CHECKING:
    from pathlib import Path

TIMES = [0.0, 100.0, 250.0]
ROOT_NODES = (100, 101, 200, 201)


def build(*names: str) -> pc.ThermalModel:
    """A plate of two faces with nodes 100 and 101 on side 1 and 200 and 201 on side 2.

    Node 300 has no geometry, and node 100 of the submodel ``unit`` has the number of
    one that has. Each of ``names`` is a data model where the temperature of node n at
    the step s is n + s, 900 for that of the submodel.
    """
    model = pc.ThermalModel("plate")
    mesh = gmm.ThermalMesh([0.0, 0.5, 1.0], [0.0, 1.0])
    mesh.node1_start, mesh.node2_start = 100, 200
    mesh.node1_step = mesh.node2_step = 1
    plate = gmm.Rectangle((0, 0, 0), (2, 0, 0), (0, 1, 0))
    model.gmm.add(gmm.GeometryItem("plate", plate, mesh))
    tmm = model.tmm
    unit = tmm.add_submodel("unit")
    for number, submodel in ((100, unit), *((one, 0) for one in (*ROOT_NODES, 300))):
        node = pm.Node(number)
        node.T = 900.0 if submodel else float(number)
        node.capacity = 2.0
        tmm.add_node(node, submodel=submodel)
    tmm.nodes.set_type(300, pm.NodeType.BOUNDARY)
    tmm.add_conductive_coupling(100, 101, 1.0 / 3.0)
    tmm.add_radiative_coupling(100, 300, 0.5)
    for name in names:
        numbers = [100, 300, 101, 100, 201]  # Node 200 is not stored.
        data = pm.DataModel(numbers, [unit, 0, 0, 0, 0], ["root", "unit"])
        for series, scale in ((data.T, 1.0), (data.QI, 0.01)):
            series.resize(len(TIMES), len(numbers))
            series.times[:] = TIMES
            series.values[:] = scale * (np.array([900, 300, 101, 100, 201]) + np.arange(3)[:, None])
        tmm.thermal_data.models.add_model(name, data)
    return model


def rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


# -- CSV ---------------------------------------------------------------------


def test_the_network_as_csv(tmp_path: Path) -> None:
    written = pc.io.save_csv(build(), tmp_path / "new" / "folder")
    assert [path.name for path in written][:3] == ["nodes.csv", "GL.csv", "GR.csv"]
    heading, *nodes = rows(written[0])
    assert heading[:4] == ["node", "type", "T_K", "C_J_per_K"]
    assert {row[0]: row[1:4] for row in nodes} == {
        "unit:100": ["DIFFUSIVE", "900", "2"],
        **{str(one): ["DIFFUSIVE", str(one), "2"] for one in ROOT_NODES},
        "300": ["BOUNDARY", "300", "2"],
    }
    (heading, coupling) = rows(written[1])
    assert heading == ["node_1", "node_2", "GL_W_per_K"]
    assert (set(coupling[:2]), coupling[2]) == ({"100", "101"}, "0.3333333333")
    assert rows(written[2])[0][2] == "GR_m2"


def test_the_results_as_csv(tmp_path: Path) -> None:
    model = build("hot", "cold")
    written = pc.io.save_csv(model.tmm, tmp_path, models=["hot"], network=False, celsius=True)
    assert [path.name for path in written] == ["hot_T_C.csv", "hot_QI_W.csv"]
    heading, *steps = rows(written[0])
    assert heading == ["time_s", "unit:100", "300", "101", "100", "201"]
    assert [float(row[0]) for row in steps] == TIMES
    assert float(steps[2][3]) == pytest.approx(101.0 + 2.0 - 273.15)
    assert float(rows(written[1])[1][1]) == pytest.approx(9.0)  # A load is not a temperature.
    kelvin = pc.io.save_csv(model, tmp_path, models=["cold"], network=False)[0]
    assert (kelvin.name, rows(kelvin)[1][1]) == ("cold_T_K.csv", "900")


def test_an_interrupted_run_is_told(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    said: list[str] = []
    monkeypatch.setattr(pc.log, "warning", said.append)
    model = build("hot")
    model.tmm.thermal_data.models.get_model("hot").T.times[2] = 0.0
    pc.io.save_csv(model, tmp_path)
    assert ["was its run interrupted?" in text for text in said] == [True]


def test_the_same_number_in_several_submodels(tmp_path: Path) -> None:
    pc.io.save_csv(submodels.repeated_numbers(), tmp_path)
    pairs = [set(row[:2]) for row in rows(tmp_path / "GL.csv")[1:]]
    assert {"panel:1", "panel:2"} in pairs
    assert {"1", "2"} in pairs
    assert len(pairs) == 6


@pytest.mark.parametrize("save", [pc.io.save_csv, pc.io.save_paraview])
def test_names_that_cannot_be_written(tmp_path: Path, save: Any) -> None:
    model = build("orbit 1/2")
    with pytest.raises(ValueError, match="'orbit 1/2' cannot be part of the name of a file"):
        save(model, tmp_path / "out")
    with pytest.raises(KeyError, match="No data model named"):
        save(model, tmp_path / "out", models=["hot"])
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(
    not hasattr(pc.ThermalModel("probe").tmm, "one_way_couplings"),
    reason="this pycanha-core has no one-way couplings",
)
def test_one_way_couplings_as_csv(tmp_path: Path) -> None:
    model = build()
    tmm: Any = model.tmm
    tmm.one_way_couplings.add_coupling(101, 100, 2.5)
    written = pc.io.save_csv(model, tmp_path)
    assert rows(written[-1]) == [["node_1", "node_2", "GF_W_per_K"], ["101", "100", "2.5"]]
    # None now: the file of an earlier time does not stay.
    pc.io.save_csv(submodels.repeated_numbers(), tmp_path)
    assert len(rows(written[-1])) == 1


# -- ParaView ----------------------------------------------------------------


def surface(path: Path, time: float | None = None) -> Any:
    """What VTK, the library under ParaView, reads of a file, at a time if it has them."""
    reader = vtkHDFReader()
    reader.SetFileName(str(path))
    if time is None:
        reader.Update()
    else:
        reader.UpdateTimeStep(time)
    found = pv.wrap(reader.GetOutput())
    assert isinstance(found, pv.PolyData)
    return found


def stored_times(path: Path) -> list[float]:
    reader = vtkHDFReader()
    reader.SetFileName(str(path))
    reader.UpdateInformation()
    return list(reader.GetOutputInformation(0).Get(vtkStreamingDemandDrivenPipeline.TIME_STEPS()))


def test_the_state_with_the_geometry(tmp_path: Path) -> None:
    model = build()
    (path,) = pc.io.save_paraview(model, tmp_path)
    assert path == tmp_path / "state.vtkhdf"
    read = surface(path)
    mesh = model.gmm.mesh
    np.testing.assert_allclose(read.points, mesh.vertices)
    np.testing.assert_array_equal(read.faces.reshape(-1, 4)[:, 1:], mesh.triangles)
    # Two triangles for each face, with the node of each side and the values of that node.
    for side, nodes in (("side1", {100, 101}), ("side2", {200, 201})):
        numbers = read.cell_data[f"node_{side}"]
        assert set(numbers.tolist()) == nodes
        np.testing.assert_array_equal(read.cell_data[f"T_K_{side}"], numbers)
        np.testing.assert_array_equal(read.cell_data[f"C_J_per_K_{side}"], 2.0)


def test_every_time_of_a_transient(tmp_path: Path) -> None:
    written = pc.io.save_paraview(build("hot case"), tmp_path, state=False)
    assert [path.name for path in written] == ["hot case.vtkhdf"]
    assert stored_times(written[0]) == TIMES
    for step, time in enumerate(TIMES):
        read = surface(written[0], time)
        assert read.n_cells == 4
        numbers = read.cell_data["node_side1"]
        # Node 100 of the geometry, not that of the submodel, at 900 K.
        np.testing.assert_allclose(read.cell_data["T_K_side1"], numbers + step)
        np.testing.assert_allclose(read.cell_data["QI_W_side1"], 0.01 * (numbers + step), rtol=1e-6)
        behind = read.cell_data["node_side2"]
        expected = np.where(behind == 201, 201.0 + step, np.nan)  # Node 200 is not stored.
        np.testing.assert_allclose(read.cell_data["T_K_side2"], expected)


def test_a_side_without_a_node_is_not_a_number(tmp_path: Path) -> None:
    model = build()
    model.tmm.add_node(pm.Node(-1))  # What the mesh writes for no node.
    lonely = gmm.Rectangle((0, 0, 1), (2, 0, 1), (0, 1, 1))
    model.gmm.add(gmm.GeometryItem("lonely", lonely, gmm.ThermalMesh()))
    (path,) = pc.io.save_paraview(model, tmp_path)
    read = surface(path)
    assert int(np.isnan(read.cell_data["T_K_side1"]).sum()) == 2


def test_what_cannot_be_written_for_paraview(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no geometry"):
        pc.io.save_paraview(submodels.repeated_numbers(), tmp_path)
    model = build("state")
    with pytest.raises(ValueError, match="pass state=False"):
        pc.io.save_paraview(model, tmp_path)
    assert len(pc.io.save_paraview(model, tmp_path, state=False)) == 1


def test_values_with_other_times_and_models_without_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    said: list[str] = []
    monkeypatch.setattr(pc.log, "warning", said.append)
    model = build("hot")
    model.tmm.thermal_data.models.get_model("hot").QI.times[1] = 50.0
    model.tmm.thermal_data.models.add_model("empty", pm.DataModel([100]))
    (path,) = pc.io.save_paraview(model, tmp_path, state=False)
    assert "QI_W_side1" not in surface(path).cell_data
    empty, hot = sorted(said)
    assert "'empty' has no values" in empty
    assert "'hot': ['QI'] have other times" in hot
