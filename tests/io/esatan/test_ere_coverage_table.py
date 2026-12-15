"""The analysis-case coverage table against the reader: every construct and code has a row.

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
from pycanha.io.esatan.cases import WorkbenchSession, read_esatan_ere, read_esatan_erk
from pycanha.io.esatan.cases.ere import ANALYSIS_ATTRIBUTES, PROCEDURES
from pycanha.io.esatan.cases.ere_coverage import HAND_OPTIONS, ere_rows, ere_table
from pycanha.io.esatan.cases.selections import CONDITION_PROCEDURES
from pycanha.io.esatan.lang.signatures import CODES as BINDING_CODES

if TYPE_CHECKING:
    from pathlib import Path

#: The reader's modules, and the language modules whose codes take its prefix.
_READER_MODULES = ("executor.py", "ere.py", "selections.py", "load.py", "products.py")
_PREFIXED_MODULES = ("interpreter.py",)

#: Codes of the property handler the analysis-case reader shares with the
#: radiative-case reader (``DEFINE_PROPERTY``).
_SHARED_CODES = {"ERE_PROPERTY_TARGET", "ERE_PROPERTY_DATA", "ERE_PROPERTY_PERIOD"}


def _source(package: str, name: str) -> str:
    return resources.files(package).joinpath(name).read_text(encoding="utf-8")


def codes_the_reader_gives() -> set[str]:
    """Every code an analysis-case read can report, read from the code itself."""
    found: set[str] = set(_SHARED_CODES)
    for name in _READER_MODULES:
        text = _source("pycanha.io.esatan.cases", name)
        found |= set(re.findall(r'"(ERE_[A-Z_]+)"', text))
        found |= {
            f"ERE_{code}"
            for code in re.findall(
                r'\b(?:self|executor)\.(?:info|warning|unsupported|error)\(\s*"([A-Z_]+)"', text
            )
        }
    for name in _PREFIXED_MODULES:
        text = _source("pycanha.io.esatan.lang", name)
        found |= {f"ERE_{code}" for code in re.findall(r'self\._error\(\s*"([A-Z_]+)"', text)}
    parser = _source("pycanha.io.esatan.lang", "parser.py")
    found |= {f"ERE_{code}" for code in re.findall(r'f"\{prefix\}_([A-Z_]+)"', parser)}
    found |= {f"ERE_{code}" for code in BINDING_CODES}
    return found


def test_every_procedure_argument_and_option_has_a_row() -> None:
    table = ere_table()
    for name, procedure in PROCEDURES.items():
        assert ("ere", name) in table
        for param in procedure.signature.params:
            assert ("ere", f"{name}({param.name})") in table
            for choice in param.choices:
                assert ("ere", f'{name}({param.name}="{choice}")') in table
    for argument, options in HAND_OPTIONS.items():
        name, param = argument.rstrip(")").split("(")
        assert param in {p.name for p in PROCEDURES[name].signature.params}
        for option in options:
            assert ("ere", f'{argument[:-1]}="{option}")') in table


def test_every_attribute_and_named_procedure_has_a_row() -> None:
    table = ere_table()
    for name in ANALYSIS_ATTRIBUTES:
        assert ("ere", f"attribute {name}") in table
        assert ("ere", f"read {name}") in table
    for name in CONDITION_PROCEDURES:
        assert table.row("ere", name).status is Status.RECORDED


def test_every_code_the_reader_gives_has_a_row_and_no_row_names_another() -> None:
    given = codes_the_reader_gives()
    named = ere_table().codes()
    assert given - named == set()
    assert named - given == set()


def test_the_census_could_fail() -> None:
    """The negative control: a code no row names is caught."""
    assert "ERE_NOT_A_CODE" not in ere_table().codes()
    assert codes_the_reader_gives() | {"ERE_NOT_A_CODE"} != ere_table().codes()


def test_a_construct_that_loses_something_states_its_consequence() -> None:
    for row in ere_rows():
        if row.effect is not Effect.NONE:
            assert row.consequence
        assert row.status in Status


_EVERY_CONSTRUCT = """BEGIN_MODEL M
INTEGER err = 0, i = 0;
REAL d[2, 2] = {0.0, 1.0, 10.0, 2.0}, v[2], q = 2.0;
LOGICAL flag = TRUE;
STRING name = "x";
POINT up = [0.0, 0.0, 1.0];
PROPERTY p;
BOUNDARY_CONDITION B;
CAPACITANCE_OVERRIDE O;
CONTACT_ZONE Z;
CONDUCTOR U;
ANALYSIS_CASE A;
p = DEFINE_PROPERTY(dependence = "TIME", data = d, error_code = err);
DEFINE_ANALYSIS_CASE(analysis_case = A, title = "a", description = "b", solver = "ESATAN",
    analysis_case_type = "Single Radiative Case", radiative_case = R,
    working_directory = "w", template_file = "t.tpl", analysis_file = "a.d", error_code = err,
    initial_condition_time = 10.0);
A.TITLE = "c";
name = A.TITLE;
B = HEAT_LOAD_PER_FACE(reference = "S", value = p, scope = "in eclipse",
    heater_control_method = "Thermostat", thermostat_ref = "S", on_temperature = 1.0,
    off_temperature = 2.0, mode_steady_state = "Set-Point", error_code = err);
B.VALUE = 12.0;
O = DEFINE_CAPACITANCE_OVERRIDE(element_list = {"S", "T"}, distribution = "by factors",
    factors = {0.5, 0.5}, value = 5.0);
CAPACITANCE_OVERRIDE O2 = DEFINE_CAPACITANCE_OVERRIDE(element_list = {"S"},
    distribution = "volume weighted", value = 5.0);
SET_BOUNDARY_CONDITION(boundary_condition = B, applies = flag, analysis_case = A);
SET_CAPACITANCE_OVERRIDE(analysis_case = A, capacitance_override = O, applies = TRUE);
SET_HF_MULTIPLIER(analysis_case = A, reference = "S", hf_types = "S", value = 1.1);
UNSET_HF_MULTIPLIERS(analysis_case = A);
SET_REAL_PARAMETER_VALUE(analysis_case = A, variable = q, value = 3.0, dynamic = TRUE);
UNSET_REAL_PARAMETER_VALUE(analysis_case = A, variable = "q");
FOR (i = 1; i <= 2; i = i + 1)
    v[i] = 1.0;
END_FOR
IF (flag) THEN
    GENERATE_ANALYSIS_FILE(analysis_case = A, results = "GL, REF", hf_type = "S,A,P",
        environment = 9, inactive = 8, environment_temperature = p, acd_file_contents = "Nodes",
        error_code = err);
    RUN_ANALYSIS(analysis_case = A, options = "PreProcess,Solve", error_code = err);
END_IF
DELETE err;
END_MODEL
"""


def test_a_file_using_every_construct_read_meets_none_without_a_row(tmp_path: Path) -> None:
    (tmp_path / "w").mkdir()
    (tmp_path / "w" / "t.tpl").write_text("$MODEL M\n", encoding="utf-8")
    erk = tmp_path / "r.erk"
    erk.write_text("BEGIN_MODEL M\nRADIATIVE_CASE R;\nEND_MODEL\n", encoding="utf-8")
    session = WorkbenchSession()
    read_esatan_erk(erk, session=session, on_diagnostic=lambda _: None)
    path = tmp_path / "every.ere"
    path.write_text(_EVERY_CONSTRUCT, encoding="utf-8")
    read = read_esatan_ere(path, session=session, on_diagnostic=lambda _: None)
    assert not read.diagnostics.items
    assert not read.tally.unknown
    met = set(read.tally.counts)
    assert {'RUN_ANALYSIS(options="PreProcess,Solve")', "attribute TITLE", "read TITLE"} <= met
    assert {"FOR / WHILE / REPEAT", "IF / SWITCH", "CONDUCTOR declaration"} <= met
    assert {
        'GENERATE_ANALYSIS_FILE(hf_type="S,A,P")',
        'GENERATE_ANALYSIS_FILE(acd_file_contents="Nodes")',
        'GENERATE_ANALYSIS_FILE(results="REF")',
    } <= met
    for construct in met:
        assert ere_table().row("ere", construct).status in (Status.EXACT, Status.RECORDED)


def test_the_table_renders_as_csv() -> None:
    records = list(csv.DictReader(io.StringIO(ere_table().to_csv())))
    assert len(records) == len(ere_table())
    assert tuple(records[0]) == COLUMNS
