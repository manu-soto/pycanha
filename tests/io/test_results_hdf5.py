"""Results written to HDF5 by pycanha.io.save_results and read back by load_results."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest
from scipy.sparse import csr_matrix

import pycanha as pc
import pycanha.tmm as pm

if TYPE_CHECKING:
    from pathlib import Path

ALL_DENSE = ["T", "C", "QS", "QA", "QE", "QI", "QR", "A", "APH", "EPS", "FX", "FY", "FZ"]


def build_model() -> pc.ThermalModel:
    """Four diffusive nodes and a boundary, coupled both ways, one of them heated."""
    model = pc.ThermalModel("results")
    tmm = model.tmm
    for number in (10, 15, 20, 25):
        node = pm.Node(number)
        node.T = 273.15
        node.capacity = 2e5
        tmm.add_node(node)
    space = pm.Node(99)
    space.T = 3.15
    space.type = pm.NodeType.BOUNDARY
    tmm.add_node(space)
    tmm.nodes.set_qi(15, 500.0)

    tmm.add_conductive_coupling(10, 15, 0.1)
    tmm.add_conductive_coupling(20, 25, 0.1)
    tmm.add_radiative_coupling(10, 99, 1.0)
    tmm.add_radiative_coupling(20, 99, 1.0)
    tmm.add_radiative_coupling(15, 25, 0.2)
    tmm.add_radiative_coupling(15, 99, 0.8)
    tmm.add_radiative_coupling(25, 99, 0.8)
    return model


# pycanha-core 0.23 names the solvers on the registry (``solvers.tscnrlds``,
# ``max_iters``, ``output_config``); 0.24 groups them by kind
# (``solvers.transient.crank_nicolson``, ``max_iterations``,
# ``output_attributes``). The results file does not depend on either, so the
# tests run a solve through whichever the core has.
SOLVERS_BY_KIND = hasattr(pc.ThermalModel("probe").solvers, "transient")

#: Every node attribute and both coupling histories: all a transient solver of
#: this model fills (the Jacobian needs a sensitivity solve).
STORED = {
    attribute for name, attribute in pm.DataModelAttribute.__members__.items() if name != "JAC"
}


def run_transient(model: pc.ThermalModel) -> tuple[str, pm.DataModel]:
    """Solve a transient that stores ``STORED``; the name and the data model it wrote."""
    solvers: Any = model.solvers
    if SOLVERS_BY_KIND:
        solver = solvers.transient.crank_nicolson
        solver.max_iterations = 100
        solver.tolerance = 1e-6
        solver.output_attributes = STORED
    else:
        solver = solvers.tscnrlds
        solver.max_iters = 100
        solver.abstol_temp = 1e-6
        for attribute in STORED:
            solver.output_config.add(attribute)
    solver.set_simulation_time(0.0, 50000.0, 1000.0, 5000.0)
    solver.initialize()
    solver.solve()

    names = model.tmm.thermal_data.models.model_names
    assert len(names) == 1
    return names[0], solver.output_model


def run_steady(model: pc.ThermalModel) -> None:
    solvers: Any = model.solvers
    if SOLVERS_BY_KIND:
        solver = solvers.steady.steady_state
        solver.max_iterations = 100
        solver.tolerance = 1e-8
    else:
        solver = solvers.sslu
        solver.max_iters = 100
        solver.abstol_temp = 1e-8
    solver.initialize()
    solver.solve()
    assert solver.converged if SOLVERS_BY_KIND else solver.solver_converged


def temperatures(model: pc.ThermalModel) -> dict[int, float]:
    nodes = model.tmm.nodes
    numbers = [nodes.get_node_num_from_idx(index) for index in range(nodes.num_nodes)]
    return {int(number): nodes.get_T(int(number)) for number in numbers if number is not None}


def assert_same_sparse(read: pm.SparseTimeSeries, saved: pm.SparseTimeSeries, name: str) -> None:
    assert (read.rows, read.cols, read.num_timesteps) == (
        saved.rows,
        saved.cols,
        saved.num_timesteps,
    )
    np.testing.assert_array_equal(read.times, saved.times, err_msg=name)
    for step in range(saved.num_timesteps):
        read_matrix, saved_matrix = read.at(step), saved.at(step)
        # The pattern itself, explicit zeros included, not only the values.
        np.testing.assert_array_equal(read_matrix.indptr, saved_matrix.indptr, err_msg=name)
        np.testing.assert_array_equal(read_matrix.indices, saved_matrix.indices, err_msg=name)
        np.testing.assert_array_equal(read_matrix.data, saved_matrix.data, err_msg=name)


def assert_same_matrix(
    read: pm.DenseMatrixTimeSeries, saved: pm.DenseMatrixTimeSeries, name: str
) -> None:
    assert (read.rows, read.cols, read.num_timesteps) == (
        saved.rows,
        saved.cols,
        saved.num_timesteps,
    )
    np.testing.assert_array_equal(read.times, saved.times, err_msg=name)
    for step in range(saved.num_timesteps):
        np.testing.assert_array_equal(read.at(step), saved.at(step), err_msg=name)


def assert_same_dense(read: pm.DenseTimeSeries, saved: pm.DenseTimeSeries, name: str) -> None:
    np.testing.assert_array_equal(read.times, saved.times, err_msg=name)
    np.testing.assert_array_equal(read.values, saved.values, err_msg=name)


def assert_same_data_model(loaded: pm.DataModel, original: pm.DataModel) -> None:
    assert list(loaded.node_numbers) == list(original.node_numbers)
    assert loaded.populated_attributes == original.populated_attributes
    for attribute in original.populated_attributes:
        name = attribute.name
        if name in {"KL", "KR"}:
            assert_same_sparse(
                loaded.get_sparse_attribute(attribute),
                original.get_sparse_attribute(attribute),
                name,
            )
        elif name == "JAC":
            assert_same_matrix(
                loaded.get_matrix_attribute(attribute),
                original.get_matrix_attribute(attribute),
                name,
            )
        else:
            assert_same_dense(
                loaded.get_dense_attribute(attribute),
                original.get_dense_attribute(attribute),
                name,
            )


def test_transient_results_round_trip(tmp_path: Path) -> None:
    model = build_model()
    name, original = run_transient(model)
    assert {a.name for a in original.populated_attributes} == {*ALL_DENSE, "KL", "KR"}
    path = tmp_path / "transient.h5"

    assert model.save_results(path) == [name]

    fresh = build_model()
    assert fresh.load_results(path) == [name]
    loaded = fresh.tmm.thermal_data.models.get_model(name)
    assert_same_data_model(loaded, original)

    # What the coupling histories are kept for: the flows come out the same.
    np.testing.assert_array_equal(loaded.flow_conductive(10, 15), original.flow_conductive(10, 15))
    np.testing.assert_array_equal(
        loaded.flow_radiative([10, 15], [99]), original.flow_radiative([10, 15], [99])
    )


def test_steady_state_temperatures_round_trip(tmp_path: Path) -> None:
    model = build_model()
    run_steady(model)
    solved = temperatures(model)
    assert solved[15] == max(solved.values())  # the heated node is the hottest
    path = tmp_path / "steady.h5"

    assert model.save_results(path) == []

    fresh = build_model()
    assert temperatures(fresh)[15] == 273.15
    fresh.load_results(path)
    assert temperatures(fresh) == solved


def test_jacobian_and_unusual_shapes_round_trip(tmp_path: Path) -> None:
    model = build_model()
    data = model.tmm.thermal_data.models.add_model("by_hand", pm.DataModel([10, 15, 20]))
    data.T.resize(3, 3)
    data.T.times[:] = [0.0, 10.0, 20.0]
    data.T.values[:, :] = np.arange(9.0).reshape(3, 3)
    data.QI.resize(1, 3)  # a series of its own length and times
    data.QI.times[:] = [5.0]
    data.QI.values[:, :] = [[1.0, 2.0, 3.0]]
    for step, time in enumerate((0.0, 10.0)):
        data.jacobian.push_back(time, np.full((3, 2), float(step)) + np.eye(3, 2))
        # An explicit zero is part of the sparsity pattern and has to stay.
        data.conductive_couplings.push_back(
            time,
            csr_matrix((np.array([0.5, 0.0]) + step, ([0, 1], [1, 2])), shape=(3, 3)),
        )
    original = model.tmm.thermal_data.models.get_model("by_hand")
    path = tmp_path / "by_hand.h5"

    model.save_results(path, compression="gzip")

    fresh = build_model()
    fresh.load_results(path)
    assert_same_data_model(fresh.tmm.thermal_data.models.get_model("by_hand"), original)


def test_file_is_plain_hdf5(tmp_path: Path) -> None:
    model = build_model()
    name, original = run_transient(model)
    path = tmp_path / "plain.h5"
    model.save_results(path)

    with h5py.File(path, "r") as handle:
        attrs = dict(handle.attrs)
        group: Any = handle[f"models/{name}"]
        state_numbers = np.asarray(handle["state/node_numbers"])
        node_numbers = np.asarray(group["node_numbers"])
        times = np.asarray(group["T/times"])
        values = np.asarray(group["T/values"])
        dense_kind = group["T"].attrs["kind"]
        kl: Any = group["KL"]
        sparse_kind = kl.attrs["kind"]
        last_kl = csr_matrix(
            (np.asarray(kl["data"])[-1], np.asarray(kl["indices"]), np.asarray(kl["indptr"])),
            shape=(int(kl.attrs["shape"][0]), int(kl.attrs["shape"][1])),
        )

    assert attrs["format"] == "pycanha-results"
    assert attrs["format_version"] == 1
    assert attrs["model_name"] == "results"
    np.testing.assert_array_equal(state_numbers, [10, 15, 20, 25, 99])
    np.testing.assert_array_equal(node_numbers, original.node_numbers)
    np.testing.assert_array_equal(times, original.T.times)
    np.testing.assert_array_equal(values, original.T.values)
    assert (dense_kind, sparse_kind) == ("dense", "sparse")
    last_step = original.conductive_couplings.num_timesteps - 1
    np.testing.assert_array_equal(
        last_kl.toarray(), original.conductive_couplings.at(last_step).toarray()
    )


def test_select_models_and_skip_state(tmp_path: Path) -> None:
    model = build_model()
    name, _ = run_transient(model)
    store = model.tmm.thermal_data.models
    store.add_model("other", pm.DataModel([10]))
    path = tmp_path / "selected.h5"

    assert model.save_results(path, models=["other", name, "other"], state=False) == [
        "other",
        name,
    ]
    with h5py.File(path, "r") as handle:
        assert "state" not in handle

    fresh = build_model()
    assert fresh.load_results(path, models=["other", "other"]) == ["other"]
    assert fresh.tmm.thermal_data.models.model_names == ["other"]

    with pytest.raises(KeyError, match="missing"):
        model.save_results(path, models=["missing"])
    with pytest.raises(KeyError, match="missing"):
        fresh.load_results(path, models=["missing"])


def test_name_clash_needs_overwrite(tmp_path: Path) -> None:
    model = build_model()
    name, original = run_transient(model)
    path = tmp_path / "clash.h5"
    model.save_results(path)

    fresh = build_model()
    stale = fresh.tmm.thermal_data.models.add_model(name, pm.DataModel([10]))
    stale.T.resize(1, 1)
    with pytest.raises(ValueError, match="overwrite=True"):
        fresh.load_results(path)
    assert list(fresh.tmm.thermal_data.models.get_model(name).node_numbers) == [10]

    fresh.load_results(path, overwrite=True)
    assert_same_data_model(fresh.tmm.thermal_data.models.get_model(name), original)


def test_state_needs_the_saved_nodes(tmp_path: Path) -> None:
    model = build_model()
    name, _ = run_transient(model)
    path = tmp_path / "state.h5"
    model.save_results(path)

    smaller = pc.ThermalModel("smaller")
    smaller.tmm.add_node(pm.Node(10))
    with pytest.raises(ValueError, match="state=False"):
        smaller.load_results(path)
    assert smaller.tmm.thermal_data.models.size == 0

    assert smaller.load_results(path, state=False) == [name]


def test_rejects_other_files_and_names(tmp_path: Path) -> None:
    model = build_model()
    path = tmp_path / "other.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("x", data=[1.0])
    with pytest.raises(ValueError, match="not a pycanha results file"):
        model.load_results(path)

    model.save_results(path)
    with h5py.File(path, "a") as handle:
        handle.attrs["format_version"] = 99
    with pytest.raises(ValueError, match="format version 99"):
        model.load_results(path)

    model.tmm.thermal_data.models.add_model("case/1", pm.DataModel([10]))
    with pytest.raises(ValueError, match="case/1"):
        model.save_results(path)


def test_module_functions_take_the_tmm(tmp_path: Path) -> None:
    model = build_model()
    name, original = run_transient(model)
    path = tmp_path / "tmm.h5"

    pc.io.save_results(model.tmm, path)

    fresh = build_model()
    pc.io.load_results(fresh.tmm, path)
    assert_same_data_model(fresh.tmm.thermal_data.models.get_model(name), original)


@pytest.mark.skipif(
    not hasattr(pm.DataModel(), "stefan_boltzmann"),
    reason="this pycanha-core has no Stefan-Boltzmann constant per data model",
)
def test_stefan_boltzmann_of_the_run_is_kept(tmp_path: Path) -> None:
    model = build_model()
    data: Any = model.tmm.thermal_data.models.add_model("esatan", pm.DataModel([10, 99]))
    data.stefan_boltzmann = 5.6704e-8  # ESATAN-TMS's, not CODATA's
    data.T.resize(1, 2)
    data.T.times[:] = [0.0]
    data.T.values[:, :] = [[300.0, 3.15]]
    path = tmp_path / "sigma.h5"
    model.save_results(path)

    fresh = build_model()
    fresh.load_results(path)
    loaded: Any = fresh.tmm.thermal_data.models.get_model("esatan")
    assert loaded.stefan_boltzmann == 5.6704e-8
