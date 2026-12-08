"""The radiative-case coverage table against the reader: every construct and code has a row.

The table is the reader's promise of what it does with each construct.  These
tests hold it to the reader: every procedure, argument, option value and
attribute the reader knows has a row; every diagnostic code it can give is
named by a row, and every code a row names is one it can give; and a file
using every construct the reader reads meets no construct without a row.
"""

from __future__ import annotations

import csv
import io
import re
from importlib import resources
from typing import TYPE_CHECKING

from pycanha.io.coverage import COLUMNS, Effect, Status
from pycanha.io.esatan.cases import read_esatan_erk
from pycanha.io.esatan.cases.erk import (
    ACCURACY_ATTRIBUTES,
    GENERAL_ATTRIBUTES,
    LATER_PROCEDURES,
    ORBIT_ATTRIBUTES,
    PROCEDURES,
)
from pycanha.io.esatan.cases.erk_coverage import erk_rows, erk_table
from pycanha.io.esatan.cases.mission import MISSION_ATTRIBUTES
from pycanha.io.esatan.lang.signatures import CODES as BINDING_CODES

if TYPE_CHECKING:
    from pathlib import Path

#: The reader's modules, and the language modules whose codes take its prefix.
_READER_MODULES = ("executor.py", "erk.py", "mission.py")
_PREFIXED_MODULES = ("interpreter.py",)


def _source(package: str, name: str) -> str:
    return resources.files(package).joinpath(name).read_text(encoding="utf-8")


def codes_the_reader_gives() -> set[str]:
    """Every code a radiative-case read can report, read from the code itself."""
    found: set[str] = set()
    for name in _READER_MODULES:
        text = _source("pycanha.io.esatan.cases", name)
        found |= set(re.findall(r'"(ERK_[A-Z_]+)"', text))
        found |= {f"ERK_{code}" for code in re.findall(r'_Refusal\(\s*"([A-Z_]+)"', text)}
        found |= {
            f"ERK_{code}"
            for code in re.findall(
                r'\b(?:self|executor)\.(?:info|warning|unsupported|error)\(\s*"([A-Z_]+)"', text
            )
        }
    for name in _PREFIXED_MODULES:
        text = _source("pycanha.io.esatan.lang", name)
        found |= {f"ERK_{code}" for code in re.findall(r'self\._error\(\s*"([A-Z_]+)"', text)}
    parser = _source("pycanha.io.esatan.lang", "parser.py")
    found |= {f"ERK_{code}" for code in re.findall(r'f"\{prefix\}_([A-Z_]+)"', parser)}
    found |= {f"ERK_{code}" for code in BINDING_CODES}
    return found


def test_every_procedure_argument_and_option_has_a_row() -> None:
    table = erk_table()
    for name, procedure in PROCEDURES.items():
        assert ("erk", name) in table
        for param in procedure.signature.params:
            assert ("erk", f"{name}({param.name})") in table
            for choice in param.choices:
                assert ("erk", f'{name}({param.name}="{choice}")') in table


def test_every_attribute_and_named_procedure_has_a_row() -> None:
    table = erk_table()
    for name in (*GENERAL_ATTRIBUTES, *ACCURACY_ATTRIBUTES, *MISSION_ATTRIBUTES):
        assert ("erk", f"attribute {name}") in table
        assert ("erk", f"read {name}") in table
    for name in ORBIT_ATTRIBUTES:
        assert table.row("erk", f"read {name}").status is Status.REFUSED
    for name in LATER_PROCEDURES:
        assert table.row("erk", name).status is Status.REFUSED


def test_every_code_the_reader_gives_has_a_row_and_no_row_names_another() -> None:
    given = codes_the_reader_gives()
    named = erk_table().codes()
    assert given - named == set()
    assert named - given == set()


def test_the_census_could_fail() -> None:
    """The negative control: a code no row names is caught."""
    assert "ERK_NOT_A_CODE" not in erk_table().codes()
    assert codes_the_reader_gives() | {"ERK_NOT_A_CODE"} != erk_table().codes()


def test_a_construct_that_loses_something_states_its_consequence() -> None:
    for row in erk_rows():
        if row.effect is not Effect.NONE:
            assert row.consequence
        assert row.status in Status


_EVERY_CONSTRUCT = """BEGIN_MODEL M
INTEGER err = 0, i = 0;
REAL d[2, 2] = {0.0, 1.0, 10.0, 2.0}, v[2];
LOGICAL flag = TRUE;
STRING name = "x";
POINT up = [0.0, 0.0, 1.0];
PROPERTY p;
CAVITY C;
CONFIGURATION K;
SPIN S;
BOUNDARY_CONDITION B;
RADIATIVE_CASE A;
p = DEFINE_PROPERTY(dependence = "TIME", data = d, description = "t", interpolation = "linear",
                    period = 10.0, error_code = err);
DEFINE_RADIATIVE_CASE(radiative_case = A, title = "a", description = "b",
    mission_type = "ORBITAL", prop_env = "", init_time = 0.0, geometry = "Whole Model",
    environment = TRUE);
A.TITLE = "c";
name = A.TITLE;
DEFINE_ACCURACY(radiative_case = A, control_method = "FIXED_RAYS",
    coupling_min_rays_normal = 10, coupling_min_rays_critical = 10,
    coupling_min_rays_non_critical = 10, hf_min_rays_normal = 10, hf_min_rays_critical = 10,
    hf_min_rays_non_critical = 10, ray_total_cutoff = 0.01, seed = 3, extinct = 0.01);
FOR (i = 1; i <= 2; i = i + 1)
    CALCULATE(radiative_case = A, calc_types = "VF, REF, SAF, PAF, ALBEDO_PAF", pos_index = i,
              eclipse_check = TRUE, error_code = err);
    v[i] = 1.0;
END_FOR
IF (flag) THEN
    err = 1;
END_IF
DELETE err;
END_MODEL
"""


def test_a_file_using_every_construct_read_meets_none_without_a_row(tmp_path: Path) -> None:
    path = tmp_path / "every.erk"
    path.write_text(_EVERY_CONSTRUCT, encoding="utf-8")
    read = read_esatan_erk(path, on_diagnostic=lambda _: None)
    assert not read.diagnostics.items
    assert not read.tally.unknown
    met = set(read.tally.counts)
    assert {"DEFINE_PROPERTY(period)", 'CALCULATE(calc_types="ALBEDO_PAF")'} <= met
    assert {"attribute TITLE", "read TITLE", "FOR / WHILE / REPEAT", "IF / SWITCH"} <= met
    for construct in met:
        assert erk_table().row("erk", construct).status is Status.EXACT


def test_the_table_renders_as_csv() -> None:
    records = list(csv.DictReader(io.StringIO(erk_table().to_csv())))
    assert len(records) == len(erk_table())
    assert tuple(records[0]) == COLUMNS
