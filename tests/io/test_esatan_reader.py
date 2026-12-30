from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

import pycanha as pc
from pycanha.solvers import Settings

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "esatan" / "DISC" / "DISCTR_TRANSIENT.TMD"


@pytest.mark.parametrize("engine", ["cpp", "python"])
def test_esatan_reader_populates_model(engine: str) -> None:
    tm = pc.ThermalModel(f"reader-{engine}")
    tmm = tm.tmm
    reader = pc.io.ESATANReader(tmm)

    reader.read_tmd(str(FIXTURE), engine=engine, verbose=False)

    assert tmm.nodes.num_nodes == 102
    assert tmm.nodes.num_diff_nodes == 100
    assert tmm.nodes.num_bound_nodes == 2
    assert tmm.nodes.get_T(1000) == pytest.approx(263.15)


def test_esatan_reader_rejects_unknown_engine() -> None:
    tm = pc.ThermalModel("reader-invalid")
    tmm = tm.tmm
    reader = pc.io.ESATANReader(tmm)

    with pytest.raises(ValueError, match="Unsupported ESATAN reader engine"):
        reader.read_tmd(str(FIXTURE), engine="invalid", verbose=False)


def test_python_engine_couplings_match_cpp_engine() -> None:
    models = {}
    for engine in ("cpp", "python"):
        tm = pc.ThermalModel(f"couplings-{engine}")
        pc.io.ESATANReader(tm.tmm).read_tmd(str(FIXTURE), engine=engine, verbose=False)
        models[engine] = tm.tmm

    with h5py.File(FIXTURE, "r") as handle:
        group: Any = handle["AnalysisSet1"]
        node_numbers = np.asarray(group["thermalNodes"])[:, 0]
        pairs = {
            kind: {
                (int(node_numbers[i - 1]), int(node_numbers[j - 1]))
                for i, j in np.asarray(group[f"conductors{kind}"])[:, :2]
            }
            for kind in ("GL", "GR")
        }

    assert pairs["GL"]
    assert pairs["GR"]
    for kind, attr in (("GL", "conductive_couplings"), ("GR", "radiative_couplings")):
        cpp = getattr(models["cpp"], attr)
        python = getattr(models["python"], attr)
        for n1, n2 in pairs[kind]:
            assert python.get_coupling_value(n1, n2) == pytest.approx(
                cpp.get_coupling_value(n1, n2)
            ), f"{kind}({n1},{n2})"


# A minimal TMD with the datasets, dtypes and shapes of the format.
_ALL_COLUMNS = (
    "Temperature",
    "Capacitance",
    "Total_Albedo_Heat_Source",
    "Total_Earth_Heat_Source",
    "Total_Internal_Heat_Source",
    "Total_Rest_Heat_Source",
    "Total_Solar_Heat_Source",
    "Area",
    "Solar_Absorptivity",
    "Infra-Red_Emissivity",
    "Incident_Albedo_Heat_Source",
    "Incident_Earth_Heat_Source",
    "Incident_Solar_Heat_Source",
    "X_Coordinate",
    "Y_Coordinate",
    "Z_Coordinate",
)


def _write_tmd(
    path: Path,
    nodes: list[int],
    types: str,
    columns: dict[str, list[float]],
    gl: list[tuple[int, int, int, float]] | None,
    gr: list[tuple[int, int, int, float]] | None,
    t_abs: float = 273.15,
    all_columns: tuple[str, ...] = _ALL_COLUMNS,
    models: tuple[tuple[str, int], ...] = (("MAIN", 0),),
    node_models: list[int] | None = None,
) -> None:
    """Write a TMD; conductor rows are (node index 1, node index 2, sequence, value).

    ``models`` are the main model and its submodels, each with the place of its parent from 1,
    and ``node_models`` the place there of each node's.
    """
    real = np.zeros((1, len(nodes), len(all_columns)))
    for name, values in columns.items():
        real[0, :, all_columns.index(name)] = values
    with h5py.File(path, "w") as handle:
        group = handle.create_group("AnalysisSet1")
        group.attrs["TAbs"] = t_abs
        data = group.create_group("DataGroup1")
        places = node_models or [1] * len(nodes)
        group["thermalNodes"] = np.array(list(zip(nodes, places, strict=True)), dtype=np.int32)
        group["models"] = np.array(
            [(name.encode(), parent) for name, parent in models],
            dtype=[("modelName", "S24"), ("parentId", "<i4")],
        )
        group["thermalNodesRealAttributes"] = np.array(
            [name.encode() for name in all_columns], dtype="S32"
        )
        data["thermalNodesRealData"] = real
        data["thermalNodesStringData"] = np.array([[[t.encode()] for t in types]], dtype="S24")
        data["times"] = np.array([0.0])
        for kind, rows in (("GL", gl), ("GR", gr)):
            if rows:
                group[f"conductors{kind}"] = np.array(
                    [[i, j, seq, 1] for i, j, seq, _ in rows], dtype=np.int32
                )
                data[f"conductorData{kind}"] = np.array([[[v, 1.0] for *_, v in rows]])


@pytest.mark.parametrize("engine", ["cpp", "python"])
def test_submodels_that_share_node_numbers_keep_every_node(tmp_path: Path, engine: str) -> None:
    # 1 of the main model, of PANEL and of PANEL's EDGE, and an inactive 2 of EDGE.
    path = tmp_path / "submodels.TMD"
    _write_tmd(
        path,
        [1, 1, 1, 2],
        "BDDX",
        {"Temperature": [10.0, 20.0, 30.0, 40.0]},
        [(1, 2, 1, 2.0), (2, 3, 1, 3.0), (2, 3, 2, 4.0), (3, 4, 1, 5.0)],
        [(1, 3, 1, 0.5)],
        models=(("MAIN", 0), ("PANEL", 1), ("EDGE", 2)),
        node_models=[1, 2, 3, 3],
    )
    tmm = _read(path, engine)
    panel, edge = tmm.submodel_id("panel"), tmm.submodel_id("panel__edge")
    assert panel is not None
    assert edge is not None
    assert tmm.nodes.num_nodes == 3
    assert tmm.nodes.get_T(1) == pytest.approx(283.15)
    assert tmm.nodes.get_T(1, submodel=panel) == pytest.approx(293.15)
    assert tmm.nodes.get_T(1, submodel=edge) == pytest.approx(303.15)
    gl = tmm.conductive_couplings
    assert gl.get_coupling_value(1, 1, submodel_1=0, submodel_2=panel) == 2.0
    assert gl.get_coupling_value(1, 1, submodel_1=panel, submodel_2=edge) == 7.0
    gr = tmm.radiative_couplings
    assert gr.get_coupling_value(1, 1, submodel_1=0, submodel_2=edge) == 0.5


def test_a_submodel_named_root_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "root.TMD"
    _write_tmd(
        path,
        [1, 1],
        "DD",
        {"Temperature": [10.0, 20.0]},
        [(1, 2, 1, 2.0)],
        None,
        models=(("MAIN", 0), ("ROOT", 1)),
        node_models=[1, 2],
    )
    with pytest.raises(ValueError, match="ROOT"):
        _read_python(path)


def test_submodels_of_different_numbers_are_read_flat(tmp_path: Path) -> None:
    path = tmp_path / "flat.TMD"
    _write_tmd(
        path,
        [1, 2],
        "BD",
        {"Temperature": [10.0, 20.0]},
        [(1, 2, 1, 2.0)],
        None,
        models=(("MAIN", 0), ("PANEL", 1)),
        node_models=[1, 2],
    )
    tmm = _read_python(path)
    assert tmm.nodes.get_T(2) == pytest.approx(293.15)
    assert tmm.conductive_couplings.get_coupling_value(1, 2) == 2.0


def _read(path: Path, engine: str) -> pc.tmm.ThermalMathematicalModel:
    tm = pc.ThermalModel("synthetic")
    pc.io.ESATANReader(tm.tmm).read_tmd(str(path), engine=engine, verbose=False)
    return tm.tmm


def _read_python(path: Path) -> pc.tmm.ThermalMathematicalModel:
    return _read(path, "python")


@pytest.mark.parametrize("engine", ["cpp", "python"])
def test_parallel_conductors_are_added(tmp_path: Path, engine: str) -> None:
    # A TMD lists each of several conductors between the same two nodes as a
    # row with its sequence number; they are added.
    path = tmp_path / "dup.TMD"
    _write_tmd(
        path,
        nodes=[1, 2, 3, 98, 99],
        types="DDDBB",
        columns={"Temperature": [11.4, -9.0, -21.9, 0.0, -270.0]},
        gl=[(1, 2, 1, 0.5), (1, 2, 2, 0.3), (2, 3, 1, 1.0), (2, 3, 2, 0.4), (2, 4, 1, 0.2)],
        gr=[(1, 5, 1, 0.01), (3, 5, 1, 0.02), (3, 5, 2, 0.06)],
    )
    tmm = _read(path, engine)
    gl, gr = tmm.conductive_couplings, tmm.radiative_couplings
    assert gl.get_coupling_value(1, 2) == pytest.approx(0.8)
    assert gl.get_coupling_value(2, 3) == pytest.approx(1.4)
    assert gl.get_coupling_value(2, 98) == pytest.approx(0.2)
    assert gr.get_coupling_value(1, 99) == pytest.approx(0.01)
    assert gr.get_coupling_value(3, 99) == pytest.approx(0.08)


def test_python_engine_uses_file_tabs(tmp_path: Path) -> None:
    # A deck run with TABS = 0.0 stores absolute temperatures.
    path = tmp_path / "kelvin.TMD"
    _write_tmd(
        path,
        nodes=[1, 2],
        types="DB",
        columns={"Temperature": [300.0, 3.15]},
        gl=[(1, 2, 1, 1.0)],
        gr=[(1, 2, 1, 0.1)],
        t_abs=0.0,
    )
    tmm = _read_python(path)
    assert tmm.nodes.get_T(1) == pytest.approx(300.0)
    assert tmm.nodes.get_T(2) == pytest.approx(3.15)


@pytest.mark.parametrize("engine", ["cpp", "python"])
def test_the_constant_of_the_run_comes_with_its_temperatures(tmp_path: Path, engine: str) -> None:
    """A node that radiates 100 W to a cold boundary balances where the file says."""
    sigma, power, conductance, space = 5.6686e-8, 100.0, 0.25, 3.0
    balance = (power / (sigma * conductance) + space**4) ** 0.25
    path = tmp_path / "sigma.TMD"
    _write_tmd(
        path,
        nodes=[1, 2, 99],
        types="DDB",
        columns={
            "Temperature": [balance - 273.15, balance - 273.15, space - 273.15],
            "Total_Internal_Heat_Source": [power, 0.0, 0.0],
        },
        gl=[(1, 2, 1, 1.0)],
        gr=[(1, 3, 1, conductance)],
    )
    with h5py.File(path, "a") as handle:
        handle["AnalysisSet1"].attrs["StefanBoltzmann"] = sigma
    tm = pc.ThermalModel("constant")
    pc.io.ESATANReader(tm.tmm).read_tmd(str(path), engine=engine, verbose=False)
    assert tm.tmm.stefan_boltzmann == sigma

    solver = tm.solvers.steady.steady_state
    solver.set_settings(Settings(tolerance=1e-10, max_iterations=200))
    solver.initialize()
    solver.solve()
    assert tm.tmm.nodes.get_T(1) == pytest.approx(balance, abs=1e-6)


def test_a_file_without_the_constant_leaves_that_of_the_model(tmp_path: Path) -> None:
    path = tmp_path / "plain.TMD"
    _write_tmd(path, [1, 2], "DB", {"Temperature": [20.0, 0.0]}, [(1, 2, 1, 1.0)], None)
    tm = pc.ThermalModel("plain")
    tm.tmm.stefan_boltzmann = 5.5e-8
    pc.io.ESATANReader(tm.tmm).read_tmd(str(path))
    assert tm.tmm.stefan_boltzmann == 5.5e-8


def test_python_engine_reads_partial_node_dump(tmp_path: Path) -> None:
    # DMPTMD(' ', 'NODES(QI, T), CONDUCTORS', ...) writes only those columns.
    path = tmp_path / "partial.TMD"
    _write_tmd(
        path,
        nodes=[1, 2, 99],
        types="DDB",
        columns={
            "Temperature": [20.0, 1.5, -270.0],
            "Total_Internal_Heat_Source": [10.0, 0.0, 0.0],
        },
        gl=[(1, 2, 1, 1.0)],
        gr=[(2, 3, 1, 0.05)],
        all_columns=("Temperature", "Total_Internal_Heat_Source"),
    )
    tmm = _read_python(path)
    assert tmm.nodes.get_T(1) == pytest.approx(293.15)
    assert tmm.nodes.get_qi(1) == pytest.approx(10.0)
    assert tmm.nodes.get_qi(2) == pytest.approx(0.0)


def test_python_engine_reads_model_without_gl(tmp_path: Path) -> None:
    # A model with no GL conductor has no conductorsGL / conductorDataGL.
    path = tmp_path / "nogl.TMD"
    _write_tmd(
        path,
        nodes=[1, 99],
        types="DB",
        columns={"Temperature": [20.0, -270.0]},
        gl=None,
        gr=[(1, 2, 1, 0.1)],
    )
    tmm = _read_python(path)
    assert tmm.radiative_couplings.get_coupling_value(1, 99) == pytest.approx(0.1)


def _parallel_records() -> list[str]:
    return [
        r.message
        for r in pc.log.records(200)
        if r.level is pc.LogLevel.INFO and "parallel conductors" in r.message
    ]


@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_a_file_read_twice_gives_the_same_couplings(tmp_path: Path, engine: str) -> None:
    path = tmp_path / "twice.TMD"
    temperatures = {"Temperature": [10.0, 20.0]}
    _write_tmd(path, [1, 2], "DD", temperatures, [(1, 2, 1, 2.0), (2, 1, 2, 1.0)], [(1, 2, 1, 0.5)])
    tm = pc.ThermalModel("twice")
    for _ in range(2):
        tm.read_tmd(str(path), engine=engine)
    assert tm.tmm.conductive_couplings.get_coupling_value(1, 2) == 3.0
    assert tm.tmm.radiative_couplings.get_coupling_value(1, 2) == 0.5


def test_python_engine_names_the_submodels_of_parallel_conductors(tmp_path: Path) -> None:
    path = tmp_path / "submodels.TMD"
    _write_tmd(
        path,
        [1, 1],
        "DD",
        {"Temperature": [10.0, 20.0]},
        [(1, 2, 1, 3.0), (1, 2, 2, 4.0)],
        None,
        models=(("MAIN", 0), ("PANEL", 1)),
        node_models=[1, 2],
    )
    pc.log.clear_records()
    _read_python(path)
    assert "GL(1,panel:1) x2" in "".join(_parallel_records())


def test_python_engine_records_parallel_conductors(tmp_path: Path) -> None:
    path = tmp_path / "dup.TMD"
    _write_tmd(
        path,
        nodes=[1, 2, 3, 99],
        types="DDDB",
        columns={"Temperature": [1.0, 2.0, 3.0, -270.0]},
        gl=[(1, 2, 1, 0.5), (2, 1, 2, 0.3), (2, 3, 1, 1.0)],
        gr=[(1, 4, 1, 0.01), (4, 1, 2, 0.02)],
    )
    pc.log.clear_records()
    _read_python(path)
    assert _parallel_records() == [
        "TMD: 2 node pairs have parallel conductors, added into one coupling each: "
        "GL(1,2) x2, GR(1,99) x2"
    ]


def test_python_engine_reads_the_first_dump(tmp_path: Path) -> None:
    path = tmp_path / "dumps.TMD"
    _write_tmd(
        path,
        nodes=[1, 2],
        types="DB",
        columns={"Temperature": [10.0, 20.0]},
        gl=[(1, 2, 1, 1.0)],
        gr=None,
    )
    # A second dump with other values, as a transient run writes.
    with h5py.File(path, "a") as handle:
        data: Any = handle["AnalysisSet1/DataGroup1"]
        real = np.asarray(data["thermalNodesRealData"])
        strings = np.asarray(data["thermalNodesStringData"])
        cond = np.asarray(data["conductorDataGL"])
        for name, first, second in (
            ("thermalNodesRealData", real, real + 50.0),
            ("thermalNodesStringData", strings, strings),
            ("conductorDataGL", cond, cond * 3.0),
        ):
            del data[name]
            data[name] = np.concatenate([first, second])
    tmm = _read_python(path)
    assert tmm.nodes.get_T(1) == pytest.approx(283.15)
    assert tmm.conductive_couplings.get_coupling_value(1, 2) == pytest.approx(1.0)


def test_python_engine_keeps_node_types(tmp_path: Path) -> None:
    path = tmp_path / "types.TMD"
    _write_tmd(
        path,
        nodes=[5, 3, 99, 7],
        types="DBBD",
        columns={"Temperature": [1.0, 2.0, 3.0, 4.0]},
        gl=[(1, 2, 1, 1.0)],
        gr=None,
    )
    tmm = _read_python(path)
    assert tmm.nodes.num_nodes == 4
    assert tmm.nodes.get_type(3) == pc.NodeType.BOUNDARY
    assert tmm.nodes.get_type(99) == pc.NodeType.BOUNDARY
    assert tmm.nodes.get_type(7) == pc.NodeType.DIFFUSIVE
    assert tmm.nodes.get_T(7) == pytest.approx(277.15)


def test_default_engine_is_python(tmp_path: Path) -> None:
    # A file without GL: read by the default engine.
    path = tmp_path / "nogl.TMD"
    _write_tmd(
        path,
        nodes=[1, 99],
        types="DB",
        columns={"Temperature": [20.0, -270.0]},
        gl=None,
        gr=[(1, 2, 1, 0.1)],
    )
    model = pc.ThermalModel.from_esatan_tmd(str(path))
    assert model.tmm.radiative_couplings.get_coupling_value(1, 99) == pytest.approx(0.1)
