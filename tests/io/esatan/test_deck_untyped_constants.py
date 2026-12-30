"""User constants of ``$CONSTANTS`` defined before any type header, without a type of their own."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import pycanha as pc
from pycanha.io import esatan
from pycanha.io.esatan import fortran
from pycanha.io.esatan_reader import ESATANReader

if TYPE_CHECKING:
    from pathlib import Path


def _read(
    tmp_path: Path, constants: str, heat: str = "0.0"
) -> tuple[ESATANReader, pc.ThermalModel]:
    path = tmp_path / "untyped.d"
    path.write_text(
        f"$MODEL UNTYPED\n$NODES\nD1 = 'a', T = 0.0, QI = {heat};\n$CONSTANTS\n{constants}"
        "$ENDMODEL UNTYPED\n",
        encoding="utf-8",
    )
    model = pc.ThermalModel("untyped")
    reader = ESATANReader(model)
    reader.parse_analysis_file(path)
    return reader, model


@pytest.mark.parametrize(
    ("expr", "kind"),
    [
        ("5", "INTEGER"),
        ("-5", "INTEGER"),
        ("7 / 2", "INTEGER"),
        ("5.0", "REAL"),
        ("1E1", "REAL"),
        ("7 / 2.0", "REAL"),
        ("2 * (1.5 + 1)", "REAL"),
        # A name: only what is written before the first one counts.
        ("A", "INTEGER"),
        ("A * 2.0", "INTEGER"),
        ("1 - A * 1.5 + 0.5", "INTEGER"),
        ("SQRT(16.0)", "INTEGER"),
        ("2 * SQRT(16.0)", "INTEGER"),
        ("2.0 * A", "REAL"),
        ("5D-1 * A", "REAL"),
        ("2 + 1.5 * A", "REAL"),
        ("0 * 1.5 + A", "REAL"),
        ("-(1.5 * A)", "REAL"),
    ],
)
def test_the_type_of_an_expression(expr: str, kind: str) -> None:
    assert fortran.untyped_kind(expr) == kind


def test_a_whole_constant_divides_as_an_integer(tmp_path: Path) -> None:
    reader, model = _read(tmp_path, "N = 5;\nM = N + 2;\n", heat="N / 2 * 10.0 + M / 2")
    parameters = model.tmm.parameters
    assert [parameters.get_parameter(name) for name in ("N", "M")] == [5, 7]
    assert model.tmm.nodes.get_qi(1) == 23.0
    assert reader.untyped_integers == {"N", "M"}
    assert reader.folded_constants == {"N", "M"}


def test_a_whole_constant_drives_the_formulas_that_never_truncate_it(tmp_path: Path) -> None:
    reader, model = _read(tmp_path, "K = 5;\n", heat="(K + 1) * 10.0 - K / 4.0 + 1 / 2")
    assert model.tmm.nodes.get_qi(1) == 58.75
    model.tmm.parameters.set_parameter("K", 8.0)
    model.tmm.formulas.apply_formulas()
    assert model.tmm.nodes.get_qi(1) == 88.0
    assert not reader.folded_constants


def test_initial_gives_a_whole_constant_another_value(tmp_path: Path) -> None:
    path = tmp_path / "initial.d"
    path.write_text(
        "$MODEL WHOLE\n$NODES\nD1 = 'a', T = 0.0, C = 10.0, QI = K * 10.0;\n"
        "D2 = 'b', T = 0.0, C = 10.0, QI = M * 1.0;\nB9 = 's', T = 0.0;\n"
        "$CONDUCTORS\nGL(1,9) = 1.0;\nGL(2,9) = 1.0;\n"
        "$CONSTANTS\nK = 5;\nM = K * 1.5;\n$CONTROL\nNLOOP = 100;\nRELXCA = 1.0E-6;\n"
        "$SUBROUTINES\n$INITIAL\n      K = 7.9\n$EXECUTION\n      CALL SOLVFM\n"
        "$OUTPUTS\n$ENDMODEL WHOLE\n",
        encoding="utf-8",
    )
    # K = 7 and M = INT(7 * 1.5) = 10, each over 1 W/K to 0 degrees.
    model = pc.ThermalModel("whole")
    ESATANReader(model).parse_analysis_file(path, apply_initial=True)
    parameters = model.tmm.parameters
    assert [parameters.get_parameter(name) for name in ("K", "M")] == [7.0, 10.0]
    assert [model.tmm.nodes.get_qi(number) for number in (1, 2)] == [70.0, 10.0]

    result = esatan.run(path)
    assert [result.model.tmm.nodes.get_T(number) for number in (1, 2)] == pytest.approx(
        [343.15, 283.15], abs=1e-3
    )


@pytest.mark.parametrize(
    "constants",
    [
        "BIG = 99999999999999999999;\n",
        "BIG = 3000000000;\n",
        "REAL*R = 2.0;\nBIG = R * 1.0E30;\n",
        "REAL*R = 1.0E300;\nBIG = R * 1.0E300;\n",
        "INTEGER*BIG = 99999999999999999999;\n",
    ],
)
def test_a_value_too_large_for_an_integer_is_reported(tmp_path: Path, constants: str) -> None:
    reader, model = _read(tmp_path, constants + "NEXT = 3;\n", heat="NEXT * 1.0")
    assert not model.tmm.parameters.contains("BIG")
    assert model.tmm.nodes.get_qi(1) == 3.0
    messages = [d.message for d in reader.diagnostics if d.code == "DECK_CONSTANT_NOT_READ"]
    assert len(messages) == 1
    assert "'BIG'" in messages[0]
    assert "largest" in messages[0]


def test_a_real_constant_stays_real(tmp_path: Path) -> None:
    reader, model = _read(tmp_path, "R = 5.0;\nS = 2.0 * R;\n", heat="R / 2 * 10.0 + S")
    assert isinstance(model.tmm.parameters.get_parameter("S"), float)
    assert model.tmm.nodes.get_qi(1) == 35.0
    assert not reader.untyped_integers
    assert "DECK_CONSTANT_TRUNCATED" not in reader.diagnostics.codes()


def test_a_value_the_type_cuts_is_said(tmp_path: Path) -> None:
    reader, model = _read(tmp_path, "REAL*R = 2.5;\nN = R * 3.0;\nL = -R;\nH = 7 / 2;\n")
    parameters = model.tmm.parameters
    assert [parameters.get_parameter(name) for name in ("R", "N", "L", "H")] == [2.5, 7, -2, 3]
    said = [d.message for d in reader.diagnostics if d.code == "DECK_CONSTANT_TRUNCATED"]
    assert [message.split(":")[0] for message in said] == [
        f"$CONSTANTS '{name}'" for name in ("N", "L", "H")
    ]


def test_a_text_constant_needs_no_type(tmp_path: Path) -> None:
    reader, model = _read(tmp_path, "NAME = 'PANEL';\n")
    assert model.tmm.parameters.get_parameter("NAME") == "PANEL"
    assert "DECK_CONSTANT_NOT_READ" not in reader.diagnostics.codes()
