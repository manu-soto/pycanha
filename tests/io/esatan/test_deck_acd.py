"""The analysis case definition file of a ``.d`` file: static radiative results.

The files are written here with h5py, in the layout ESATAN-TMS writes, with
made-up numbers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest

import pycanha as pc
from pycanha.io.esatan.acd import AcdError, acd_path, read_acd
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path

    from pycanha.io.diagnostics import DiagnosticCollector

_PAIR = np.dtype(
    [
        ("relativeSubmodelPathI", "S8"),
        ("nodeNumberI", "<i4"),
        ("relativeSubmodelPathJ", "S8"),
        ("nodeNumberJ", "<i4"),
    ]
)
# Datasets are allocated in chunks larger than what they hold: the tail is junk.
_CHUNK = 8
_JUNK = -1.0e9


def _chunked(group: h5py.Group, name: str, values: np.ndarray, count: int | None) -> None:
    data = (
        np.full(_CHUNK, _JUNK, dtype=values.dtype)
        if values.dtype.names is None
        else (np.zeros(_CHUNK, dtype=values.dtype))
    )
    data[: len(values)] = values
    dataset = group.create_dataset(name, data=data, maxshape=(None,), chunks=(_CHUNK,))
    if count is not None:
        dataset.attrs["count"] = np.int32(count)


def _write_acd(
    path: Path,
    *,
    pairs: list[tuple[bytes, int, bytes, int]],
    gr: list[float],
    nodes: tuple[int, ...] = (1, 2, 3, 99),
    solar: tuple[float, ...] = (0.0, 12.5, 3.0, 0.0),
    times: int = 0,
    dependent: int = 0,
    arrays: int = 0,
    version: int = 2,
    pair_dtype: Any = _PAIR,
) -> None:
    with h5py.File(path, "w") as handle:
        handle.attrs["versionNumber"] = np.int32(version)
        mission = handle.create_group("Mission")
        mission.attrs["numberOfTimes"] = np.int32(times)
        mission.attrs["numberOfArcs"] = np.int32(0)
        mission.attrs["numberOfWavebands"] = np.int32(0)
        model = handle.create_group("ModelData")
        _chunked(model, "ThermalNodeList", np.array(nodes, dtype=np.int32), len(nodes))
        static = model.create_group("Static")
        _chunked(static, "SolarFluxes", np.array(solar), len(solar))
        _chunked(static, "AlbedoFluxes", np.array([0.5, 0.0, 0.0, 0.0]), 4)
        _chunked(static, "PlanetFluxes", np.array([0.0, 0.0, 1.5, 0.0]), 4)
        conductors = static.create_group("RadiativeConductors")
        conductors.attrs["count"] = np.int32(len(gr))
        _chunked(conductors, "NodePairs", np.array(pairs, dtype=pair_dtype), None)
        _chunked(conductors, "Values", np.array(gr), None)
        for name in ("SolarFluxes", "RadiativeConductors"):
            model.create_group(f"TimeDependent/{name}").attrs["count"] = np.int32(dependent)
        model.create_group("Arrays").attrs["numberOfArrays"] = np.int32(arrays)
        handle.create_group("Submodels")


_DECK = (
    "$MODEL Probe_Case, ACDFILE\n"
    "$CONSTANTS\n$REAL\nQBASE = 2.0;\n"
    "$NODES\nD1 = 'a', T = 20.0, C = 1.0, QS = 7.0;\nD2 = 'b', T = 10.0, C = 1.0, QS = QBASE;\n"
    "D3 = 'c', T = 0.0, C = 1.0;\nB99 = 'space', T = -270.0;\n"
    "$CONDUCTORS\nGL(1, 2) = 0.4;\nGR(1, 99) = 0.05;\n"
    "$ENDMODEL Probe_Case\n"
)
_PAIRS = [(b"", 1, b"", 2), (b"", 1, b"", 99), (b"", 2, b"", 99), (b"", 3, b"", 99)]
_GR = [0.2, 0.1, 0.3, 0.25]


def _read_deck(
    tmp_path: Path, deck: str = _DECK
) -> tuple[pc.ThermalModel, ESATANReader, DiagnosticCollector]:
    path = tmp_path / "probe_case.d"
    path.write_text(deck, encoding="utf-8")
    tm = pc.ThermalModel("acd")
    reader = ESATANReader(tm)
    return tm, reader, reader.parse_analysis_file(path)


def test_static_results_are_read(tmp_path: Path) -> None:
    _write_acd(tmp_path / "PROBE_CASE.acd", pairs=_PAIRS, gr=_GR)
    tm, _, diagnostics = _read_deck(tmp_path)
    gr = tm.tmm.radiative_couplings
    assert gr.get_coupling_value(1, 2) == pytest.approx(0.2)
    # As ESATAN-TMS: the deck's conductor of the same pair is a parallel one.
    assert gr.get_coupling_value(1, 99) == pytest.approx(0.15)
    assert gr.get_coupling_value(3, 99) == pytest.approx(0.25)
    nodes = tm.tmm.nodes
    # As ESATAN-TMS: the fluxes replace what $NODES gave, a formula included.
    assert (nodes.get_qs(1), nodes.get_qs(2), nodes.get_qs(3)) == (0.0, 12.5, 3.0)
    assert not list(tm.tmm.formulas.formulas)
    assert nodes.get_qa(1) == pytest.approx(0.5)
    assert nodes.get_qe(3) == pytest.approx(1.5)
    assert diagnostics.codes() == {
        "DECK_ACD_READ",
        "DECK_ACD_REPLACES",
        "DECK_PARALLEL_CONDUCTORS",
        "DECK_STEFAN",
    }


@pytest.mark.parametrize(
    "variant",
    [
        {"version": 3},
        {"times": 12},
        {"dependent": 5},
        {"arrays": 1},
        {"pairs": [*_PAIRS, (b"SUB", 4, b"", 99)], "gr": [*_GR, 9.0]},
        {"solar": (0.0, 12.5, 3.0)},
        {
            "pair_dtype": np.dtype(
                [("pathI", "S8"), ("nodeI", "<i4"), ("pathJ", "S8"), ("nodeJ", "<i4")]
            )
        },
    ],
)
def test_a_file_with_more_is_not_used_at_all(tmp_path: Path, variant: dict[str, Any]) -> None:
    arguments: dict[str, Any] = {"pairs": _PAIRS, "gr": _GR, **variant}
    _write_acd(tmp_path / "PROBE_CASE.acd", **arguments)
    tm, _, diagnostics = _read_deck(tmp_path)
    assert diagnostics.codes() == {"DECK_ACD_NOT_READ", "DECK_STEFAN"}
    # Nothing of it: the deck's values stand.
    assert tm.tmm.nodes.get_qs(1) == pytest.approx(7.0)
    assert tm.tmm.radiative_couplings.get_coupling_value(1, 99) == pytest.approx(0.05)


def test_a_strict_reader_raises(tmp_path: Path) -> None:
    _write_acd(tmp_path / "PROBE_CASE.acd", pairs=_PAIRS, gr=_GR, times=12)
    path = tmp_path / "probe_case.d"
    path.write_text(_DECK, encoding="utf-8")
    with pytest.raises(EsatanParseError):
        ESATANReader(pc.ThermalModel("acd"), strict=True).parse_analysis_file(path)


def test_a_missing_file_is_reported(tmp_path: Path) -> None:
    tm, _, diagnostics = _read_deck(tmp_path)
    assert diagnostics.codes() == {"DECK_ACD_MISSING", "DECK_STEFAN"}
    assert tm.tmm.nodes.get_qs(1) == pytest.approx(7.0)


def test_inactive_and_unknown_nodes(tmp_path: Path) -> None:
    deck = _DECK.replace("D3 = 'c'", "X3 = 'c'")
    pairs = [*_PAIRS, (b"", 2, b"", 50)]
    _write_acd(tmp_path / "PROBE_CASE.acd", pairs=pairs, gr=[*_GR, 0.7])
    _, reader, diagnostics = _read_deck(tmp_path, deck)
    # The inactive node's conductor is kept aside, with its flux.
    assert ("GR", 3, 99, 0.25) in reader.inactive_conductors
    assert reader.inactive_nodes[3].qs == pytest.approx(3.0)
    assert diagnostics.counts()["DECK_ACD_UNKNOWN_NODE"] == 1


def test_the_file_name_follows_the_model(tmp_path: Path) -> None:
    deck = tmp_path / "x.d"
    assert acd_path(deck, "Probe_Case") is None
    (tmp_path / "probe_case.ACD").write_bytes(b"")
    found = acd_path(deck, "Probe_Case")
    assert found is not None
    assert found.name == "probe_case.ACD"


def test_read_acd_uses_the_counts(tmp_path: Path) -> None:
    path = tmp_path / "M.acd"
    _write_acd(path, pairs=_PAIRS, gr=_GR)
    data = read_acd(path)
    assert data.node_numbers.tolist() == [1, 2, 3, 99]
    assert data.gr_pairs.tolist() == [[1, 2], [1, 99], [2, 99], [3, 99]]
    assert data.gr_values.tolist() == _GR
    assert set(data.fluxes) == {"QS", "QA", "QE"}
    _write_acd(path, pairs=_PAIRS, gr=_GR, version=1)
    with pytest.raises(AcdError, match="version 1"):
        read_acd(path)
