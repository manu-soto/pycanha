"""The analysis-file coverage table has to agree with the reader.

:mod:`pycanha.io.esatan.deck_coverage` states, construct by construct, what the
``.d`` reader does.  Every row has a small deck here; reading it must give what
the row says:

* ``supported`` -- no diagnostic above info, and the probe (when there is one)
  finds the construct read with its ESATAN meaning;
* ``lossy`` -- read (the probe passes), with the row's diagnostic;
* ``dropped`` -- the row's diagnostic, a warning or an error, and the probe fails;
* ``unsupported`` -- the read raises;
* ``ignored`` -- no diagnostic above info, and the probe fails: a gap the table
  admits to, which this keeps honest until it is closed.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest

import pycanha as pc
import pycanha.io.esatan_reader as reader_module
from pycanha.io import ESATANReader
from pycanha.io.diagnostics import Severity
from pycanha.io.esatan import deck_coverage
from pycanha.io.esatan.errors import EsatanParseError

if TYPE_CHECKING:
    from collections.abc import Callable

    from pycanha.io.diagnostics import DiagnosticCollector

_TWO_NODES = "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nD2 = 'b', T = 30.0, C = 1.0;\n"
# A submodel, written before the main model's blocks.
_SUBA = (
    "$MODEL SUBA\n$NODES\nD5 = 'c', T = 1.0, C = 1.0;\nD12 = 'd', T = 2.0, C = 1.0;\n"
    "$ENDMODEL SUBA\n"
)
_CX_ARRAY = "$ARRAYS\n$REAL\nCX(2, 2) = 0.0, 1.0, 100.0, 2.0;\n"
_KVEC_ARRAY = "$ARRAYS\n$REAL\nKVEC(3) = 1.0, 2.0, 3.0;\n"
# pycanha's Stefan-Boltzmann constant: the radiative conductors draw no warning.
_PYCANHA_STEFAN = "$CONSTANTS\n$CONTROL\nSTEFAN = 5.670374419E-8;\n"


@dataclass(frozen=True)
class Example:
    """A deck body that exercises one construct, and how to tell it was read."""

    body: str
    options: str = ""
    probe: Callable[[pc.ThermalModel, ESATANReader], bool] | None = None
    files: dict[str, str] = field(default_factory=dict)
    read_kwargs: dict[str, Any] = field(default_factory=dict)
    setup: Callable[[Path], None] | None = None
    """Writes what else the deck needs into its folder."""


def _gl(tm: pc.ThermalModel, n1: int, n2: int) -> float:
    return float(tm.tmm.conductive_couplings.get_coupling_value(n1, n2))


def _t(tm: pc.ThermalModel, node: int) -> float:
    return float(tm.tmm.nodes.get_T(node)) if tm.tmm.nodes.is_node(node) else float("nan")


def _sm(tm: pc.ThermalModel, name: str) -> int:
    """The id of a pycanha-core submodel by name (0 when there is none: never a node there)."""
    found = tm.tmm.submodel_id(name)
    return found if found is not None else 0


def _t_sm(tm: pc.ThermalModel, name: str, node: int) -> float:
    submodel = _sm(tm, name)
    nodes = tm.tmm.nodes
    return (
        float(nodes.get_T(node, submodel=submodel))
        if nodes.is_node(node, submodel=submodel)
        else float("nan")
    )


def _gl_sm(tm: pc.ThermalModel, n1: int, n2: int, name1: str, name2: str) -> float:
    conductive = tm.tmm.conductive_couplings
    return float(
        conductive.get_coupling_value(n1, n2, submodel_1=_sm(tm, name1), submodel_2=_sm(tm, name2))
    )


def _param(tm: pc.ThermalModel, name: str) -> object:
    params = tm.tmm.parameters
    return params.get_parameter(name) if params.contains(name) else None


def _array(reader: ESATANReader, name: str) -> Any:
    return reader.arrays.get(name)


def _acd(folder: Path, *, times: int = 0) -> None:
    """A minimal analysis case definition file: QS of node 1, a GR(1, 2)."""
    pair = np.dtype(
        [
            ("relativeSubmodelPathI", "S1"),
            ("nodeNumberI", "<i4"),
            ("relativeSubmodelPathJ", "S1"),
            ("nodeNumberJ", "<i4"),
        ]
    )
    with h5py.File(folder / "COVERAGE.acd", "w") as handle:
        handle.attrs["versionNumber"] = np.int32(2)
        handle.create_group("Mission").attrs["numberOfTimes"] = np.int32(times)
        model = handle.create_group("ModelData")
        model.create_dataset("ThermalNodeList", data=np.array([1, 2], dtype=np.int32))
        static = model.create_group("Static")
        static.create_dataset("SolarFluxes", data=np.array([5.0, 0.0]))
        conductors = static.create_group("RadiativeConductors")
        conductors.create_dataset("NodePairs", data=np.array([(b"", 1, b"", 2)], dtype=pair))
        conductors.create_dataset("Values", data=np.array([0.25]))


EXAMPLES: dict[str, Example] = {
    "$MODEL name": Example(_TWO_NODES, probe=lambda tm, _r: tm.tmm.name == "COVERAGE"),
    "$MODEL ..., TEMP = unit": Example(
        "$NODES\nD1 = 'a', T = 68.0, C = 1.0;\n",
        options="TEMP = F",
        probe=lambda tm, _r: _t(tm, 1) == pytest.approx(293.15),
    ),
    "$MODEL ..., ACDFILE": Example(
        _PYCANHA_STEFAN + _TWO_NODES,
        options="ACDFILE",
        setup=_acd,
        probe=lambda tm, _r: tm.tmm.radiative_couplings.get_coupling_value(1, 2) == 0.25,
    ),
    "analysis case definition file with time-dependent data, deferred arrays, submodels": (
        Example(
            _TWO_NODES,
            options="ACDFILE",
            setup=lambda folder: _acd(folder, times=4),
            probe=lambda tm, _r: tm.tmm.nodes.get_qs(1) == 5.0,
        )
    ),
    "ACDFILE without the file": Example(_TWO_NODES, options="ACDFILE"),
    "submodels, $MODEL ... $ENDMODEL inside a model": Example(
        _SUBA + _TWO_NODES,
        probe=lambda tm, r: (
            r.submodel_nodes == {"SUBA:5": "suba:5", "SUBA:12": "suba:12"}
            and _t_sm(tm, "suba", 12) == 275.15
            and not tm.tmm.nodes.is_node(12)
        ),
    ),
    "submodel after the blocks of the model that holds it": Example(
        _TWO_NODES + "$MODEL SUBA\n$NODES\nD7 = 'c', T = 1.0;\n$ENDMODEL SUBA\n"
    ),
    "$MODEL ..., TEMP = unit of a submodel": Example(
        "$MODEL SUBA, TEMP = K\n$NODES\nD5 = 'c', T = 300.0, C = 1.0;\n$ENDMODEL SUBA\n"
        + _TWO_NODES,
        probe=lambda tm, _r: _t_sm(tm, "suba", 5) == pytest.approx(300.0) and _t(tm, 1) == 293.15,
    ),
    "$REPEAT of a submodel of the file": Example(
        _SUBA + "$MODEL SUBB\n$REPEAT SUBA\n$ENDMODEL SUBB\n" + _TWO_NODES,
        probe=lambda tm, r: (
            r.submodel_nodes["SUBB:12"] == "subb:12" and _t_sm(tm, "subb", 12) == 275.15
        ),
    ),
    "$ELEMENT / $EXTERNAL / $VIRTUAL, or $REPEAT in the main model": Example("$REPEAT OTHER\n"),
    "name of another model without its concatenation": Example(
        "$MODEL SUBA\n$NODES\nD5 = 'c', T = 1.0, C = 1.0, QI = QMAIN;\n$ENDMODEL SUBA\n"
        + _TWO_NODES
        + "$CONSTANTS\n$REAL\nQMAIN = 4.0;\n",
        probe=lambda tm, _r: tm.tmm.nodes.get_qi(5, submodel=_sm(tm, "suba")) == 4.0,
    ),
    "$CONTROL constants of a submodel": Example(
        "$MODEL SUBA\n$NODES\nD5 = 'c', T = 1.0, C = 1.0;\n"
        "$CONSTANTS\n$CONTROL\nRELXCA = 0.5;\n$ENDMODEL SUBA\n" + _TWO_NODES,
        probe=lambda _tm, r: r.control_constants.get("RELXCA") == 0.5,
    ),
    "$EXECUTION or $OUTPUTS of a submodel": Example(
        "$MODEL SUBA\n$NODES\nD5 = 'c', T = 1.0, C = 1.0;\n"
        "$EXECUTION\n      CALL SOLVFM\n$ENDMODEL SUBA\n" + _TWO_NODES,
        probe=lambda _tm, r: "$EXECUTION" not in r.block_texts,
    ),
    "$INCLUDE": Example(
        '$NODES\n$INCLUDE "coverage.nodes"\n',
        files={"coverage.nodes": "D1 = 'a', T = 20.0, C = 1.0;\n"},
        probe=lambda tm, _r: tm.tmm.nodes.is_node(1),
    ),
    "title block": Example(
        "  A TITLE LINE\n" + _TWO_NODES, probe=lambda _tm, r: r.title == "A TITLE LINE"
    ),
    "$ENDMODEL naming another model": Example(_TWO_NODES + "$ENDMODEL OTHER\n"),
    "line longer than 255 characters": Example(
        "$NODES\nD1 = 'a', T = 20.0," + " " * 260 + "C = 1.0;\n",
        probe=lambda tm, _r: tm.tmm.nodes.get_C(1) == pytest.approx(1.0),
    ),
    "character string continued with //": Example(
        "$NODES\nD1 = 'PANEL'//\n'TOP', T = 20.0, C = 1.0;\n",
        probe=lambda tm, _r: tm.tmm.nodes.is_node(1),
    ),
    "C = value or * continuation in column 1 of a data block": Example(
        "$NODES\nD1 = 'a', T = 20.0,\nC = 2.0\n* 3.0;\nD2 = 'b', T = 30.0, C = 1.0;\n",
        probe=lambda tm, _r: tm.tmm.nodes.get_C(1) == pytest.approx(6.0),
    ),
    "Fortran comment line (C or ! in column 1) in a data block": Example(
        "$NODES\nC the first node\nD1 = 'a', T = 20.0, C = 1.0;\nD2 = 'b', T = 30.0, C = 1.0;\n"
    ),
    "one-line FUNCTION in a data block": Example(
        "$CONSTANTS\nREAL*FUNCTION*TWICE(X) = 2.0 * X;\n" + _TWO_NODES
    ),
    "unknown $keyword": Example(
        "$CONSTANTS\n$REAL\nK1 = 1.0;\n$NOSUCHBLOCK\nK2 = 2.0;\n" + _TWO_NODES
    ),
    "$FLUID, $USER_... keywords": Example(_TWO_NODES + "$USER_LIBRARY\n"),
    "$PARAMETERS": Example(_TWO_NODES + "$PARAMETERS\nOLD = 1.0;\n"),
    "$CONDUCTORS or $ALIAS before $NODES": Example(
        "$CONDUCTORS\nGL(1, 2) = 1.5;\n" + _TWO_NODES,
        probe=lambda tm, _r: _gl(tm, 1, 2) == pytest.approx(1.5),
    ),
    "repeated operations block": Example(
        _TWO_NODES + "$SUBROUTINES\nC first\n$SUBROUTINES\nC second\n",
        probe=lambda _tm, r: r.block_texts["$SUBROUTINES"].split() == ["C", "first", "C", "second"],
    ),
    "$LOCALS": Example(
        "$LOCALS\n$REAL\nCP = 1.0 + 1.0;\n$NODES\nD1 = 'a', T = 20.0, C = CP * 3.0;\n",
        probe=lambda tm, _r: tm.tmm.nodes.get_C(1) == pytest.approx(6.0),
    ),
    "local constant that cannot be computed": Example(
        "$LOCALS\n$REAL\nCP = LATER * 2.0;\n" + _TWO_NODES,
        probe=lambda _tm, r: "CP" in r.locals,
    ),
    "$REAL / $INTEGER / $CHARACTER constants": Example(
        "$CONSTANTS\n$REAL\nK1 = 1.5;\nK2 = K1 * 2.0;\n$INTEGER\nN1 = 3;\n"
        "$CHARACTER\nS1 = 'ON';\n" + _TWO_NODES,
        probe=lambda tm, _r: (
            _param(tm, "K2") == pytest.approx(3.0)
            and _param(tm, "N1") == 3
            and _param(tm, "S1") == "ON"
        ),
    ),
    "$CONTROL constants": Example(
        "$CONSTANTS\n$CONTROL\nDTMIN = 0.01;\nHEADER = 'RUN';\n" + _TWO_NODES
    ),
    "repeated $CONSTANTS or $ARRAYS block": Example(
        # The second $CONSTANTS starts in the default type again.
        "$CONSTANTS\n$CHARACTER\nS1 = 'A';\n" + _TWO_NODES + "$CONSTANTS\nK2 = 2.0;\n"
        "$ARRAYS\n$REAL\nCA(2, 2) = 0.0, 1.0, 1.0, 2.0;\n"
        "$ARRAYS\n$REAL\nCB(2, 2) = 0.0, 3.0, 1.0, 4.0;\n",
        probe=lambda tm, r: (
            _param(tm, "S1") == "A"
            and _param(tm, "K2") == pytest.approx(2.0)
            and _array(r, "CA") is not None
            and _array(r, "CB") is not None
        ),
    ),
    "node defined twice": Example(_TWO_NODES + "D1 = 'again', T = 50.0;\n"),
    "node without a temperature": Example(_TWO_NODES + "D3 = 'none', C = 5.0;\n"),
    "conductor to a node that is not defined": Example(
        _TWO_NODES + "$CONDUCTORS\nGL(1, 7) = 0.5;\n"
    ),
    "constant defined twice": Example(
        "$CONSTANTS\n$REAL\nK = 1.0;\nK = 2.0;\n" + _TWO_NODES,
        probe=lambda tm, _r: _param(tm, "K") == 1.0,
    ),
    "repeated $LOCALS, $NODES, $ALIAS, $CONDUCTORS or $EVENTS block": Example(
        _TWO_NODES + "$NODES\nD3 = 'c', T = 1.0;\n",
        probe=lambda tm, _r: tm.tmm.nodes.num_nodes == 3,
    ),
    "$ALIAS": Example(
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nD2 = 'b', T = 30.0;\n"
        "$ALIAS\nPROBE = D2;\n$CONDUCTORS\nGL(1, PROBE) = 1.5;\n",
        probe=lambda tm, r: _gl(tm, 1, 2) == pytest.approx(1.5) and r.aliases == {"PROBE": 2},
    ),
    "arithmetic of literals, 1 / 2 * 10.0": Example(
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0, QI = 1 / 2 * 10.0;\n",
        probe=lambda tm, _r: tm.tmm.nodes.get_qi(1) == pytest.approx(5.0),
    ),
    "integer division of literals beside a name, K + 1 / 2": Example(
        "$CONSTANTS\n$REAL\nK = 1.0;\n$NODES\nD1 = 'a', T = 20.0, C = 1.0, QI = K + 1 / 2;\n"
    ),
    "INTEGER constant in an expression, NI / 2 * 1.0": Example(
        "$CONSTANTS\n$INTEGER\nNI = 5;\n$NODES\nD1 = 'a', T = 20.0, C = 1.0, QI = NI / 2 * 1.0;\n",
        probe=lambda tm, _r: tm.tmm.nodes.get_qi(1) == pytest.approx(2.0),
    ),
    "TABS or STEFAN in an expression": Example(
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0, QI = 1.0E-3 * TABS;\n",
        probe=lambda tm, _r: tm.tmm.nodes.get_qi(1) == pytest.approx(0.27315),
    ),
    "node label": Example(
        "$NODES\nD1 = 'PANEL''S TOP', T = 20.0;\nX2 = 'OFF', T = 0.0;\nD3, 1.0;\n",
        probe=lambda _tm, r: r.node_labels == {1: "PANEL'S TOP", 2: "OFF"},
    ),
    "D and B nodes": Example(
        "$NODES\nD1 = 'a', T = 20.0, C = 1.0;\nB2 = 'b', 30.0;\n",
        probe=lambda tm, _r: tm.tmm.nodes.get_type(2) == pc.NodeType.BOUNDARY,
    ),
    "node temperature T": Example(
        _TWO_NODES, probe=lambda tm, _r: _t(tm, 1) == pytest.approx(293.15)
    ),
    "temperature expression of a D node": Example(
        "$CONSTANTS\n$REAL\nTFIX = 50.0;\n$NODES\nD1 = 'a', T = TFIX, C = 1.0;\n",
        probe=lambda tm, _r: (
            _t(tm, 1) == pytest.approx(323.15) and not list(tm.tmm.formulas.formulas)
        ),
    ),
    "TABS assigned in an operations block": Example(
        _TWO_NODES + "$EXECUTION\n      TABS = 0.0\n",
        probe=lambda tm, _r: _t(tm, 1) == pytest.approx(20.0),
    ),
    "unit designator on a literal, 72.5[K]": Example(
        "$NODES\nD1 = 'a', T = 68.0[F], C = 1.0;\n",
        probe=lambda tm, _r: _t(tm, 1) == pytest.approx(293.15),
    ),
    "unit designator in a model whose $CONTROL resets TABS": Example(
        "$CONSTANTS\n$CONTROL\nTABS = 0.0;\n$NODES\nD1 = 'a', T = 300.0[K], C = 1.0;\n",
        probe=lambda tm, _r: _t(tm, 1) == pytest.approx(26.85),
    ),
    "TABS reset after a unit designator": Example(
        "$CONSTANTS\n$REAL\nTS = 300.0[K];\n$CONSTANTS\n$CONTROL\nTABS = 0.0;\n" + _TWO_NODES
    ),
    "QAI / QEI / QSI": Example("$NODES\nD1 = 'a', T = 20.0, QAI = 2.0, QEI = 1.0, QSI = 3.0;\n"),
    "unknown node entity": Example("$NODES\nD1 = 'a', T = 20.0, NOSUCH = 2.0;\n"),
    "inactive X nodes": Example(
        _TWO_NODES + "X3 = 'x', T = 5.0, C = 2.0;\n$CONDUCTORS\nGL(1, 3) = 1.0;\n",
        probe=lambda tm, r: 3 in r.inactive_nodes and not tm.tmm.nodes.is_node(3),
    ),
    "fluid nodes F, J, K, R, H": Example(
        "$NODES\nF5 = 'f', A = 0.1, FD = 0.01, FL = 1.0, P = 1.0E5, T = 20.0;\n"
    ),
    "supernode (= SUB:n + ...)": Example(
        _SUBA + _TWO_NODES + "D8 = 'S' = SUBA:5 + SUBA:12, T = 1.0;\n",
        probe=lambda tm, r: (
            tm.tmm.nodes.is_node(8)
            and not tm.tmm.nodes.is_node(5, submodel=_sm(tm, "suba"))
            and r.supernodes == {"8": ("SUBA:5", "SUBA:12")}
        ),
    ),
    "supernode of a submodel the file does not define": Example(
        _TWO_NODES + "D8 = 'S' = SUB:5 + SUB:12, T = 1.0;\n",
        probe=lambda tm, _r: tm.tmm.nodes.is_node(8),
    ),
    "FOR ... DO loop": Example(
        "$NODES\nFOR KL1 = 1 TO 2 DO\nDKL1, T = 1.0;\nEND DO\n",
        probe=lambda tm, _r: tm.tmm.nodes.num_nodes == 2,
    ),
    "undefined value U": Example("$NODES\nD1 = 'a', T = 20.0, C = U;\n"),
    "expression of constants and node entities": Example(
        "$CONSTANTS\n$REAL\nK1 = 2.0;\n$NODES\nD1 = 'a', T = 20.0, C = 1.0, A = 0.25;\n"
        "D2 = 'b', T = 30.0, C = K1 * 3.0;\n$CONDUCTORS\nGL(1, 2) = K1 * A1 + 0.5;\n",
        probe=lambda tm, _r: (
            _gl(tm, 1, 2) == pytest.approx(1.0) and tm.tmm.nodes.get_C(2) == pytest.approx(6.0)
        ),
    ),
    "INTRP1, NODFN1, CNDFN1, INTRP2 of order 1": Example(
        _CX_ARRAY + _TWO_NODES + "$CONDUCTORS\nGL(1, 2) = INTRP1(T1, CX, 1);\n",
        probe=lambda tm, _r: _gl(tm, 1, 2) == pytest.approx(1.2),
    ),
    "NODFNC and CNDFNC of type 1, CNDFNC of type 3 and CNDFN3": Example(
        _CX_ARRAY + _TWO_NODES + "$CONDUCTORS\nGL(1, 2) = CNDFNC(3, CX);\n",
        # The mean of CX between 20 and 30 degC.
        probe=lambda tm, _r: _gl(tm, 1, 2) == pytest.approx(1.25),
    ),
    "a REAL or INTEGER value passed to an interpolation function (20.0, not 20.0D0)": Example(
        _CX_ARRAY + _TWO_NODES + "$CONDUCTORS\nGL(1, 2) = INTRP1(20.0, CX, 1);\n"
    ),
    "Fortran's functions of real numbers (SQRT, EXP, LOG, SIN, MAX, MIN, ABS, MOD...), "
    "TIMEM": Example(
        _TWO_NODES + "$CONDUCTORS\nGL(1, 2) = MAX(SQRT(T1 + 5.0), 0.1 * TIMEM);\n",
        probe=lambda tm, _r: _gl(tm, 1, 2) == pytest.approx(5.0),
    ),
    "interpolation of another order, INT, NINT and SIGN of a real, TIMEN, TIMEO, DTIMEU": Example(
        _CX_ARRAY + _TWO_NODES + "$CONDUCTORS\nGL(1, 2) = INTRP1(T1, CX, 0);\n"
    ),
    "GL, GR": Example(
        _PYCANHA_STEFAN + _TWO_NODES + "$CONDUCTORS\nGL(1, 2) = 1.5;\nGR(1, 2) = 0.25;\n",
        probe=lambda tm, _r: (
            _gl(tm, 1, 2) == pytest.approx(1.5)
            and tm.tmm.radiative_couplings.get_coupling_value(1, 2) == pytest.approx(0.25)
        ),
    ),
    "STEFAN other than pycanha's constant, the default included": Example(
        _TWO_NODES + "$CONDUCTORS\nGR(1, 2) = 0.25;\n",
        probe=lambda tm, _r: tm.tmm.stefan_boltzmann == pytest.approx(5.6686e-8, rel=1e-12),
    ),
    "solver control constants: RELXCA, NLOOP, TIMEO, TIMEND, DTIMEI, OUTINT": Example(
        "$CONSTANTS\n$CONTROL\nRELXCA = 0.001;\nNLOOP = 500;\n" + _TWO_NODES,
        probe=lambda _tm, r: r.solver_settings.max_iterations == 500,
    ),
    "METHOD of a transient (in $CONTROL, or set to a number in $EXECUTION)": Example(
        "$CONSTANTS\n$CONTROL\nMETHOD = 2;\n" + _TWO_NODES,
        probe=lambda _tm, r: r.solver_settings.formula_iterations == 0,
    ),
    "parallel conductors": Example(
        _TWO_NODES + "$CONDUCTORS\nGL(1, 2) = 1.0;\nGL(2, 1) = 0.5;\n",
        probe=lambda tm, _r: _gl(tm, 1, 2) == pytest.approx(1.5),
    ),
    "GF (one-way fluidic)": Example(
        _TWO_NODES + "$CONDUCTORS\nGF(1, 2) = 1.0;\n",
        probe=lambda tm, _r: (
            tm.tmm.one_way_couplings.get_coupling_value(1, 2) == pytest.approx(1.0)
            and not tm.tmm.one_way_couplings.coupling_exists(2, 1)
        ),
    ),
    "GV (view factor), VFAC called": Example(
        _PYCANHA_STEFAN + "$NODES\nD1 = 'a', T = 20.0, C = 1.0, A = 2.0, EPS = 0.5;\n"
        "D2 = 'b', T = 30.0, C = 1.0, A = 2.0, EPS = 0.8;\n"
        "$CONDUCTORS\nGV(1, 2) = 1.0;\n$INITIAL\n      CALL VFAC\n",
        probe=lambda tm, _r: (
            tm.tmm.radiative_couplings.get_coupling_value(1, 2)
            == pytest.approx(2.0 / (1 / 0.5 + 1 / 0.8 - 1))
        ),
    ),
    "GV to a node that is not active, or between nodes without area": Example(
        _TWO_NODES + "$CONDUCTORS\nGV(1, 2) = 0.5;\n$INITIAL\n      CALL VFAC\n"
    ),
    "GV (view factor), no VFAC call": Example(_TWO_NODES + "$CONDUCTORS\nGV(1, 2) = 0.5;\n"),
    "M, GP (fluid loop)": Example(_TWO_NODES + "$CONDUCTORS\nM(1, 2) = 0.5;\nGP(1, 2) = 2.0;\n"),
    "unrecognised conductor definition": Example(_TWO_NODES + "$CONDUCTORS\nGX(1, 2) = 0.5;\n"),
    "conductor to a submodel node, GL(SUB:n, m)": Example(
        _SUBA + _TWO_NODES + "$CONDUCTORS\nGL(SUBA:5, 2) = 0.5;\n",
        probe=lambda tm, _r: _gl_sm(tm, 5, 2, "suba", "root") == 0.5,
    ),
    "conductor to a submodel the file does not define": Example(
        _TWO_NODES + "$CONDUCTORS\nGL(SUB:1, 2) = 0.5;\n"
    ),
    "GV between submodels": Example(
        _SUBA
        + "$MODEL SUBB\n$NODES\nD7 = 'e', T = 1.0, C = 1.0;\n$ENDMODEL SUBB\n"
        + _TWO_NODES
        + "$CONDUCTORS\nGV(SUBA:5, SUBB:7) = 0.5;\n"
    ),
    "conductor between two constituents of one supernode": Example(
        _SUBA
        + _TWO_NODES
        + "D8 = 'S' = SUBA:5 + SUBA:12, T = 1.0;\n"
        + "$CONDUCTORS\nGL(SUBA:5, SUBA:12) = 3.0;\nGL(1, 8) = 0.5;\n",
        probe=lambda tm, _r: _gl(tm, 1, 8) == 0.5,
    ),
    "constituent of a supernode named above the model that defines the supernode": Example(
        "$MODEL MID\n$MODEL LEAF\n$NODES\nD5 = 'c', T = 1.0, C = 1.0;\n$ENDMODEL LEAF\n"
        "$NODES\nD9 = 'p' = LEAF:5, T = 1.0, C = 1.0;\n$ENDMODEL MID\n"
        + _TWO_NODES
        + "$CONDUCTORS\nGL(MID:LEAF:5, 1) = 0.5;\n",
        probe=lambda tm, _r: (
            tm.tmm.nodes.is_node(9, submodel=_sm(tm, "mid"))
            and _gl_sm(tm, 9, 1, "mid", "root") == 0.5
        ),
    ),
    "two-dimensional real array": Example(
        _CX_ARRAY + _TWO_NODES,
        probe=lambda _tm, r: _array(r, "CX") is not None and _array(r, "CX")[1, 1] == 2.0,
    ),
    "one-dimensional array": Example(
        _KVEC_ARRAY + _TWO_NODES,
        probe=lambda _tm, r: _array(r, "KVEC") is not None and list(_array(r, "KVEC")) == [1, 2, 3],
    ),
    "character array": Example(
        "$ARRAYS\n$CHARACTER\nNAMES(2) = 'AB', 'CD';\n" + _TWO_NODES,
        probe=lambda _tm, r: (
            _array(r, "NAMES") is not None and list(_array(r, "NAMES")) == ["AB", "CD"]
        ),
    ),
    "/SIZE = n/": Example(
        "$ARRAYS\n$REAL\nTB(2, 2) /SIZE = 6/ = 1.0, 2.0, 3.0, 4.0;\n" + _TWO_NODES,
        probe=lambda _tm, r: _array(r, "TB") is not None,
    ),
    "more values than the dimensions, KV(2) = 1.0, 2.0, 3.0": Example(
        "$ARRAYS\n$REAL\nKV(2) = 1.0, 2.0, 3.0;\n" + _TWO_NODES,
        probe=lambda _tm, r: _array(r, "KV") is not None and len(_array(r, "KV")) == 3,
    ),
    "array definition that cannot be read": Example(
        "$ARRAYS\n$INTEGER\nIV(2) = 1, 2.5;\n" + _TWO_NODES
    ),
    "unit designators on an array, (2, n)[K, .]": Example(
        "$ARRAYS\n$REAL\nTK(2, 2)[K, .] = 300.0, 1.0, 400.0, 2.0;\n" + _TWO_NODES,
        probe=lambda _tm, r: (
            _array(r, "TK") is not None and _array(r, "TK")[0, 0] == pytest.approx(26.85)
        ),
    ),
    "$TABLE of one or two variables": Example(
        "$ARRAYS\n$TABLE\nTB(X)\n1.0, 2.0,\n3.0, 4.0;\n" + _TWO_NODES,
        probe=lambda _tm, r: "TB" in r.tables,
    ),
    "$TABLE of three variables, or with a row that does not match its list": Example(
        "$ARRAYS\n$TABLE\nT2(X, Y)\nX = 1.0, 2.0,\nY = 5.0, 0.1;\n" + _TWO_NODES
    ),
    "/DEFERRED/ array": Example("$ARRAYS\n$REAL\nDF(2, 3) /DEFERRED/;\n" + _TWO_NODES),
    "array element in an expression, KVEC(2)": Example(
        _KVEC_ARRAY + _TWO_NODES + "$CONDUCTORS\nGL(1, 2) = KVEC(2);\n",
        probe=lambda tm, _r: _gl(tm, 1, 2) == pytest.approx(2.0),
    ),
    "array element out of bounds or undefined": Example(
        _KVEC_ARRAY + _TWO_NODES + "$CONDUCTORS\nGL(1, 2) = KVEC(7);\n"
    ),
    "$EVENTS": Example(_TWO_NODES + "$EVENTS\n$TIMESTEP\nE1 = 10.0;\n"),
    "$INITIAL": Example(
        _TWO_NODES + "$INITIAL\n      QI1 = 5.0\n",
        probe=lambda tm, _r: tm.tmm.nodes.get_qi(1) == pytest.approx(5.0),
    ),
    "straight-line $INITIAL, apply_initial=True": Example(
        _TWO_NODES + "$INITIAL\n      QI1 = 5.0\n",
        read_kwargs={"apply_initial": True},
        probe=lambda tm, _r: tm.tmm.nodes.get_qi(1) == pytest.approx(5.0),
    ),
    "$INITIAL with control flow or calls, apply_initial=True": Example(
        _TWO_NODES + "$INITIAL\n      IF (T1 .GT. 0.0) QI1 = 5.0\n",
        read_kwargs={"apply_initial": True},
        probe=lambda tm, _r: tm.tmm.nodes.get_qi(1) == pytest.approx(5.0),
    ),
    "$EXECUTION, $VARIABLES1, $VARIABLES2, $SUBROUTINES": Example(
        _TWO_NODES + "$EXECUTION\n      CALL SOLVFM\n"
    ),
    "$OUTPUTS": Example(_TWO_NODES + "$OUTPUTS\n      CALL PRNDTB(' ', 'T', CURRENT)\n"),
}

_REPORTED = (Severity.WARNING, Severity.UNSUPPORTED, Severity.ERROR)


def _read(
    example: Example, tmp_path: Path
) -> tuple[pc.ThermalModel, ESATANReader, DiagnosticCollector]:
    """Read the example's deck; return the model, the reader and its diagnostics."""
    options = f", {example.options}" if example.options else ""
    deck = tmp_path / "coverage.d"
    deck.write_text(
        f"$MODEL COVERAGE{options}\n{example.body}$ENDMODEL COVERAGE\n", encoding="utf-8"
    )
    for name, text in example.files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    if example.setup is not None:
        example.setup(tmp_path)
    tm = pc.ThermalModel("coverage")
    reader = ESATANReader(tm)
    diagnostics = reader.parse_analysis_file(deck, **example.read_kwargs)
    return tm, reader, diagnostics


def test_the_inventory_is_well_formed() -> None:
    table = deck_coverage.rows()
    assert len({row.construct for row in table}) == len(table), "a construct is listed twice"
    for row in table:
        assert row.pycanha_status in deck_coverage.STATUSES, row.construct
        assert row.block, row.construct
        if row.pycanha_status in ("lossy", "dropped"):
            assert row.code.startswith("DECK_"), row.construct


def test_every_row_has_an_example_and_every_example_a_row() -> None:
    constructs = {row.construct for row in deck_coverage.rows()}
    assert constructs == set(EXAMPLES)


@pytest.mark.parametrize("row", deck_coverage.rows(), ids=lambda row: row.construct)
def test_the_row_states_what_the_reader_does(row: deck_coverage.Row, tmp_path: Path) -> None:
    example = EXAMPLES[row.construct]
    if row.pycanha_status == "unsupported":
        with pytest.raises(EsatanParseError):
            _read(example, tmp_path)
        return
    tm, reader, diagnostics = _read(example, tmp_path)
    reported = {d.code for d in diagnostics if d.severity in _REPORTED}
    # bool(): a probe comparing numpy values returns a numpy bool.
    read_as_in_esatan = bool(example.probe(tm, reader)) if example.probe is not None else None
    if row.pycanha_status in ("supported", "ignored"):
        assert not reported, reported
    else:
        assert row.code in reported, (row.code, reported)
    if row.code and row.pycanha_status == "supported":
        assert row.code in diagnostics.codes()
    if row.pycanha_status in ("supported", "lossy"):
        assert read_as_in_esatan is not False
    else:
        assert read_as_in_esatan is not True


def test_every_code_the_reader_reports_is_described() -> None:
    # The reader and the module that joins a file's submodels into one model.
    submodels_module = importlib.import_module("pycanha.io.esatan.submodels")
    source = "".join(
        Path(str(module.__file__)).read_text(encoding="utf-8")
        for module in (reader_module, submodels_module)
    )
    reported = set(re.findall(r'"(DECK_[A-Z0-9_]+)"', source))
    assert reported <= deck_coverage.codes(), sorted(reported - deck_coverage.codes())


def test_the_csv_has_one_line_per_construct() -> None:
    text = deck_coverage.to_csv(deck_coverage.rows())
    lines = text.strip().splitlines()
    assert lines[0] == ",".join(deck_coverage.COLUMNS)
    assert len(lines) == len(deck_coverage.rows()) + 1
