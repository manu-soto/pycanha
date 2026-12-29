"""Files of operations blocks: PRNCSV, SAVET, FETCHT and DMPTMD (own numbers)."""

from __future__ import annotations

import math
import struct
from datetime import datetime
from typing import TYPE_CHECKING, Any

import h5py
import pycanha_core as pcc
import pytest

from pycanha import ThermalModel
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import (
    OpsUnsupportedError,
    Output,
    ThermalModelView,
    default_library,
    utilities,
)
from pycanha.io.esatan.ops.files import read_temperatures, write_temperatures
from pycanha.tmm import ThermalMathematicalModel, keys

from .blocks import run_block

if TYPE_CHECKING:
    from pathlib import Path

TABS = 273.15
MOMENT = datetime(2026, 12, 15, 3, 33, 10)
#: number: (deck temperature, C, QI, label, boundary), defined out of order
NODES = {
    30: (40.0, 50.0, 0.0, "PLATE C", False),
    10: (20.0, 100.0, 1.0, "PLATE A", False),
    20: (60.0, 300.0, 2.0, "PLATE B", False),
    99: (-270.0, 0.0, 0.0, "SPACE", True),
}
GL = {(10, 20): 0.5, (20, 30): 0.25}
GR = {(30, 99): 0.2, (10, 30): 0.1}


@pytest.fixture(autouse=True)
def _clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(utilities, "now", lambda: MOMENT)


@pytest.fixture
def model() -> ThermalModel:
    tm = ThermalModel("FILES")
    for number, (t, c, qi, _, boundary) in NODES.items():
        node = pcc.tmm.Node(number)
        node.T = t + TABS
        if boundary:
            node.type = pcc.tmm.NodeType.BOUNDARY
        else:
            node.C, node.qi = c, qi
        tm.tmm.add_node(node)
    for (a, b), g in GL.items():
        tm.tmm.add_conductive_coupling(a, b, g)
    for (a, b), g in GR.items():
        tm.tmm.add_radiative_coupling(a, b, g)
    tm.tmm.parameters.add_parameter("UCR", 1.5)
    tm.tmm.parameters.add_parameter("UCI", 3)
    tm.tmm.parameters.add_parameter("TAG", "X")
    return tm


def _view(model: ThermalModel) -> ThermalModelView:
    labels = {n: v[3] for n, v in NODES.items()}
    return ThermalModelView(model, temperature_offset=TABS, labels=labels, control={})


def _run(view: ThermalModelView, output: Output, *lines: str) -> DiagnosticCollector:
    diagnostics = DiagnosticCollector()
    run_block(view, *lines, library=default_library(), output=output, diagnostics=diagnostics)
    return diagnostics


def _e(value: float) -> str:
    return f"{value:.15E}"


def test_prncsv_writes_a_heading_then_rows(model: ThermalModel, tmp_path: Path) -> None:
    view, output = _view(model), Output(tmp_path)
    _run(
        view,
        output,
        "CALL PRNCSV(' ', 'T', CURRENT, 'NODE', 'temps.csv')",
        "T10 = 30.0D0",
        "TIMEN = 10.0D0",
        "CALL PRNCSV(' ', 'T', CURRENT, 'NODE', 'temps.csv')",
    )
    lines = (tmp_path / "temps.csv").read_bytes().decode().split("\r\n")
    temps = [NODES[n][0] for n in (10, 20, 30, 99)]
    assert lines == [
        "pycanha;  MODEL FILES;  TIME 15 December  2026  03:33:10",
        " ",
        "TIME,T10,T20,T30,T99,",
        " " + _e(0.0) + "," + "".join(f"{_e(t)}," for t in temps),
        " " + _e(10.0) + "," + "".join(f"{_e(t)}," for t in [30.0, *temps[1:]]),
        "",
    ]


def test_prncsv_orders_by_entity_or_by_node(model: ThermalModel, tmp_path: Path) -> None:
    output = Output(tmp_path)
    _run(
        _view(model),
        output,
        "CALL PRNCSV('#10-20', 'T, QI', CURRENT, 'ENTITY', 'tq.csv')",
        "CALL PRNCSV('#10-20', 'T, QI', CURRENT, 'NODE', 'tqn.csv')",
        "CALL PRNCSV('#20-99', 'GR, GL', CURRENT, 'ENTITY', 'cond.csv')",
    )
    heading = {
        name: (tmp_path / name).read_bytes().decode().split("\r\n")[2]
        for name in ("tq.csv", "tqn.csv", "cond.csv")
    }
    assert heading["tq.csv"] == "TIME,T10,T20,QI10,QI20,"
    assert heading["tqn.csv"] == "TIME,T10,QI10,T20,QI20,"
    assert (
        heading["cond.csv"]
        == "TIME,GR:(30;10),GR:(30;99),GR:(99;30),GL:(20;10),GL:(20;30),GL:(30;20),"
    )
    row = (tmp_path / "cond.csv").read_bytes().decode().split("\r\n")[3]
    assert row == " " + _e(0.0) + "," + "".join(
        f"{_e(g)}," for g in (0.1, 0.2, 0.2, 0.5, 0.25, 0.25)
    )


def test_prncsv_refuses_conductors_by_node_and_needs_a_directory(model: ThermalModel) -> None:
    with pytest.raises(OpsUnsupportedError):
        run_block(
            _view(model),
            "CALL PRNCSV(' ', 'GL', CURRENT, 'NODE', 'c.csv')",
            library=default_library(),
            output=Output(),
        )


def test_savet_and_fetcht(model: ThermalModel, tmp_path: Path) -> None:
    view, output = _view(model), Output(tmp_path)
    _run(view, output, "CALL SAVET(CURRENT)", "T10 = 99.0D0", "T99 = 0.0D0")
    raw = (tmp_path / "FILES.UNF").read_bytes()
    temps = [NODES[n][0] for n in (10, 20, 30, 99)]
    assert raw == struct.pack("<3i", 4, 4, 4) + struct.pack("<i4di", 32, *temps, 32)
    assert read_temperatures(tmp_path / "FILES.UNF") == temps
    diagnostics = _run(view, output, "CALL FETCHT(CURRENT)")
    assert not diagnostics.codes()
    assert [model.tmm.nodes.get_T(n) - TABS for n in (10, 99)] == pytest.approx([20.0, -270.0])


def test_fetcht_without_a_fitting_file_changes_nothing(model: ThermalModel, tmp_path: Path) -> None:
    view, output = _view(model), Output(tmp_path)
    assert _run(view, output, "CALL FETCHT(CURRENT)").codes() == {"OPS_NO_FILE"}
    write_temperatures(tmp_path / "FILES.UNF", [1.0, 2.0])
    assert _run(view, output, "CALL FETCHT(CURRENT)").codes() == {"OPS_BAD_FILE"}
    (tmp_path / "FILES.UNF").write_bytes(b"\x00\x01")
    assert _run(view, output, "CALL FETCHT(CURRENT)").codes() == {"OPS_BAD_FILE"}
    assert model.tmm.nodes.get_T(10) == 20.0 + TABS


def _read(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with h5py.File(path, "r") as handle:
        handle.visititems(
            lambda name, item: out.__setitem__(
                name, item[()] if isinstance(item, h5py.Dataset) else None
            )
        )
        description = handle["AnalysisSet1/DataGroup1"].attrs["Description"]
        out["@solution"] = bytes(description[0]).decode()  # pyright: ignore[reportIndexIssue]
    return out


def test_dmptmd_writes_nodes_and_conductors(model: ThermalModel, tmp_path: Path) -> None:
    view, output = _view(model), Output(tmp_path)
    _run(
        view,
        output,
        "TIMEN = 10.0D0",
        "CALL DMPTMD(' ', 'NODES, CONDUCTORS', CURRENT, ' ')",
        "TIMEN = 20.0D0",
        "T10 = 40.0D0",
        "CALL DMPTMD(' ', 'NODES, CONDUCTORS', CURRENT, ' ')",
        "CALL DMPTMD(' ', 'NODES, CONDUCTORS', CURRENT, ' ')",
    )
    first, second = _read(tmp_path / "FILES.TMD"), _read(tmp_path / "FILES.TMD2")
    assert first["AnalysisSet1/thermalNodes"].tolist() == [[10, 1], [20, 1], [30, 1], [99, 1]]
    assert first["AnalysisSet1/DataGroup1/times"].tolist() == [10.0, 20.0]
    real = first["AnalysisSet1/DataGroup1/thermalNodesRealData"]
    assert real.shape == (2, 4, 16)
    assert real[:, 0, 0].tolist() == [20.0, 40.0]
    assert real[0, :, 1].tolist() == [100.0, 300.0, 50.0, 0.0]
    strings = first["AnalysisSet1/DataGroup1/thermalNodesStringData"][0].tolist()
    assert strings == [[b"D", b"PLATE A"], [b"D", b"PLATE B"], [b"D", b"PLATE C"], [b"B", b"SPACE"]]
    assert first["AnalysisSet1/conductorsGL"].tolist() == [[1, 2, 1, 1], [2, 3, 1, 1]]
    assert first["AnalysisSet1/conductorsGR"].tolist() == [[1, 3, 1, 1], [3, 4, 1, 1]]
    assert first["AnalysisSet1/DataGroup1/conductorDataGR"][1].tolist() == [[0.1, 1.0], [0.2, 1.0]]
    assert (first["@solution"], second["@solution"]) == ("Solution number 1", "Solution number 2")
    assert second["AnalysisSet1/DataGroup1/times"].tolist() == [20.0]


def test_dmptmd_of_a_subset_and_of_the_constants(model: ThermalModel, tmp_path: Path) -> None:
    view, output = _view(model), Output(tmp_path)
    view.control["TIMEN"] = 5.0
    _run(
        view,
        output,
        "CALL DMPTMD('#20-99', 'NODES(T, QI), CONDUCTORS(GL)', CURRENT, 'PART')",
        "CALL DMPTMD(' ', 'CONSTANTS', CURRENT, 'CONS')",
    )
    part = _read(tmp_path / "PART.TMD")
    assert part["AnalysisSet1/thermalNodesRealAttributes"].tolist() == [
        b"Temperature",
        b"Total_Internal_Heat_Source",
    ]
    assert part["AnalysisSet1/thermalNodesStringAttributes"].tolist() == [b"Type"]
    assert part["AnalysisSet1/conductorsGL"].tolist() == [[1, 2, 1, 1]]  # GL(20, 30) in the subset
    assert "AnalysisSet1/conductorsGR" not in part
    cons = _read(tmp_path / "CONS.TMD")
    assert cons["AnalysisSet1/userConstantsReal"]["name"].tolist() == [b"UCR"]
    assert cons["AnalysisSet1/DataGroup1/userConstantsIntegerData"].tolist() == [[3]]
    assert cons["AnalysisSet1/userConstantsString"]["name"].tolist() == [b"TAG"]
    assert cons["AnalysisSet1/DataGroup1/userConstantsStringData"].tolist() == [[b"X"]]
    names = cons["AnalysisSet1/controlConstantsReal"].tolist()
    values = cons["AnalysisSet1/DataGroup1/controlConstantsRealData"][0]
    assert values[names.index(b"TIMEN")] == 5.0
    assert math.isnan(values[names.index(b"DTIMEI")])
    assert "AnalysisSet1/thermalNodes" not in cons


def test_a_dump_holds_the_defaults_of_the_control_constants(
    model: ThermalModel, tmp_path: Path
) -> None:
    view = _view(model)
    view.control.update({"DAMPT": 0.25, "WIDTH": 132, "OUTIME": "NONE"})
    _run(view, Output(tmp_path), "CALL DMPTMD(' ', 'CONSTANTS', CURRENT, ' ')")
    cons = _read(tmp_path / "FILES.TMD")

    def value(kind: str, name: bytes) -> Any:
        names = cons[f"AnalysisSet1/controlConstants{kind}"].tolist()
        return cons[f"AnalysisSet1/DataGroup1/controlConstants{kind}Data"][0][names.index(name)]

    assert [value("Real", n) for n in (b"DAMPT", b"DAMPM", b"INBALA")] == [0.25, 0.5, 1.0e10]
    assert [value("Integer", n) for n in (b"WIDTH", b"PRGFBK")] == [132, 10]
    assert [value("String", n) for n in (b"OUTIME", b"FORMAT")] == [b"NONE", b"*"]
    # No default: undefined until the model or a solver sets them.
    assert math.isnan(value("Real", b"RELXCA"))
    assert value("Integer", b"NLOOP") == 2**31 - 1


def test_a_dump_reads_back_into_a_pycanha_model(model: ThermalModel, tmp_path: Path) -> None:
    _run(_view(model), Output(tmp_path), "CALL DMPTMD(' ', ' ', CURRENT, ' ')")
    back = ThermalMathematicalModel.from_esatan_tmd(str(tmp_path / "FILES.TMD"))
    assert sorted(int(n) for n in back.nodes.node_numbers()) == [10, 20, 30, 99]
    first, second, values = back.conductive_couplings.to_arrays()
    found = {
        (min(int(a), int(b)), max(int(a), int(b))): float(g)
        for a, b, g in zip(first, second, values, strict=True)
    }
    assert found == GL


def test_a_dump_needs_an_output(model: ThermalModel) -> None:
    with pytest.raises(OpsUnsupportedError):
        run_block(_view(model), "CALL DMPTMD(' ', ' ', CURRENT, ' ')", library=default_library())


def test_the_routines_are_in_the_default_library() -> None:
    assert {"PRNCSV", "SAVET", "FETCHT", "DMPTMD"} <= set(default_library().names())


def _row(path: Path, line: int = 3) -> list[str]:
    return path.read_bytes().decode().split("\r\n")[line].split(",")[1:-1]


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.0, "0.000000000000000E+00"),
        (-0.0, "-0.000000000000000E+00"),
        (-1.25e-7, "-1.250000000000000E-07"),
        (-9.87e98, "-9.870000000000000E+98"),
        (1.5e-120, "1.500000000000000E-120"),
        (-1.5e-120, "*" * 22),  # 23 characters do not fit ES22.15
        (9.9999999999999999e99, "1.000000000000000E+100"),
        (-9.9999999999999999e99, "*" * 22),
        (math.inf, "Infinity"),
        (-math.inf, "-Infinity"),
        (math.nan, "NaN"),
    ],
)
def test_prncsv_writes_any_number(
    model: ThermalModel, tmp_path: Path, value: float, text: str
) -> None:
    """Among ordinary numbers, which are written as they are without it."""
    model.tmm.nodes.set_qi(20, value)
    _run(_view(model), Output(tmp_path), "CALL PRNCSV(' ', 'QI', CURRENT, 'ENTITY', 'q.csv')")
    assert _row(tmp_path / "q.csv") == [_e(1.0), text, _e(0.0), _e(0.0)]


def test_prncsv_of_a_group_without_nodes(model: ThermalModel, tmp_path: Path) -> None:
    _run(_view(model), Output(tmp_path), "CALL PRNCSV('NONE', 'T', CURRENT, 'NODE', 'no.csv')")
    lines = (tmp_path / "no.csv").read_bytes().decode().split("\r\n")
    assert lines[2:] == ["TIME,", " " + _e(0.0) + ",", ""]


def test_prncsv_names_the_nodes_of_submodels(model: ThermalModel, tmp_path: Path) -> None:
    panel = model.tmm.add_submodel("panel")
    node = pcc.tmm.Node(10)
    node.T, node.qi = 300.0, 7.0
    model.tmm.add_node(node, submodel=panel)
    model.tmm.conductive_couplings.add_coupling(10, 10, 0.75, submodel_1=0, submodel_2=panel)
    key = keys.parse(model.tmm, "panel:10")
    assert key is not None
    view = ThermalModelView(model, labels={10: "A", key: "A"}, control={})
    _run(
        view,
        Output(tmp_path),
        "CALL PRNCSV('A', 'T, QI', CURRENT, 'NODE', 'node.csv')",
        "CALL PRNCSV('A', 'QI, GL', CURRENT, 'ENTITY', 'entity.csv')",
    )
    texts = {
        n: (tmp_path / n).read_bytes().decode().split("\r\n") for n in ("node.csv", "entity.csv")
    }
    assert texts["node.csv"][2] == "TIME,T10,QI10,T:panel:10,QI:panel:10,"
    assert _row(tmp_path / "node.csv") == [_e(v) for v in (20.0 + TABS, 1.0, 300.0, 7.0)]
    assert (
        texts["entity.csv"][2]
        == "TIME,QI10,QI:panel:10,GL:(10;20),GL:(10;panel:10),GL:(panel:10;10),"
    )
    assert _row(tmp_path / "entity.csv") == [_e(v) for v in (1.0, 7.0, 0.5, 0.75, 0.75)]


def test_prncsv_by_node_says_what_the_first_node_lacks(model: ThermalModel, tmp_path: Path) -> None:
    """Q10 is a constant and Q20 is nothing, but QAI10, which is not held, comes before Q20."""
    model.tmm.parameters.add_parameter("Q10", 4.0)
    call = "CALL PRNCSV('#10-20', '{}', CURRENT, 'NODE', 'q.csv')"
    with pytest.raises(OpsUnsupportedError, match="QAI10"):
        run_block(
            _view(model),
            call.format("Q, QAI"),
            library=default_library(),
            output=Output(tmp_path),
        )
    model.tmm.parameters.add_parameter("Q20", 5.0)
    _run(_view(model), Output(tmp_path), call.format("T, Q"))
    assert _row(tmp_path / "q.csv") == [_e(v) for v in (20.0, 4.0, 60.0, 5.0)]
