"""The case executor on its own, with a toy procedure and a toy object.

The radiative- and analysis-case readers share the executor; what it does by
itself -- values, declarations, deletions, procedure binding, out-parameters,
the default refusals and the tally -- is tested here with no reader around it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pycanha.io.coverage import CoverageRow, CoverageTable, CoverageTally, Status
from pycanha.io.esatan.cases import WorkbenchSession
from pycanha.io.esatan.cases.executor import CaseExecutor, Procedure, tally_structure
from pycanha.io.esatan.lang import ast, parse
from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.lang.interpreter import Interpreter
from pycanha.io.esatan.lang.signatures import ArgType, Param, Signature

if TYPE_CHECKING:
    from pycanha.io.esatan.lang.signatures import Binding

#: A toy procedure: PAINT(thing = T, shade = 0.5, status = n).
PAINT = Signature(
    "PAINT",
    (
        Param(name="thing", type=ArgType.SYMBOL, required=True, kinds=("THING",)),
        Param(name="shade", type=ArgType.REAL),
        Param(name="status", type=ArgType.OUT_INTEGER),
    ),
)

#: The constructs the toy file meets, read exactly.
_CONSTRUCTS = (
    "REAL declaration",
    "INTEGER declaration",
    "THING declaration",
    "assignment",
    "element assignment",
    "DELETE",
    "PAINT",
    "PAINT(thing)",
    "PAINT(shade)",
    "PAINT(status)",
    "IF / SWITCH",
    "FOR / WHILE / REPEAT",
)


class ToyExecutor(CaseExecutor):
    """THING objects painted by PAINT."""

    object_kinds = frozenset({"THING"})

    def __init__(self, session: WorkbenchSession, diagnostics: DiagnosticCollector) -> None:
        table = CoverageTable(
            CoverageRow(file_kind="erk", group="toy", construct=name, status=Status.EXACT)
            for name in _CONSTRUCTS
        )
        super().__init__(
            session,
            diagnostics,
            CoverageTally(table, "erk"),
            prefix="TOY",
            procedures={"PAINT": Procedure(PAINT, _paint)},
        )
        self.things: dict[str, list[float]] = {}

    def declare_object(self, statement: ast.Declaration) -> None:
        self.things[statement.name] = []

    def delete_object(self, name: str) -> None:
        self.things.pop(name, None)


def _paint(executor: CaseExecutor, binding: Binding, call: ast.Call, _target: str | None) -> None:
    assert isinstance(executor, ToyExecutor)
    thing = binding.get("thing")
    shade = binding.get("shade")
    assert thing is not None
    executor.things[getattr(thing, "name", "")].append(
        float(shade) if isinstance(shade, float) else 0.0
    )
    del call


def run(body: str) -> tuple[ToyExecutor, DiagnosticCollector]:
    diagnostics = DiagnosticCollector(on_diagnostic=lambda _: None)
    executor = ToyExecutor(WorkbenchSession(), diagnostics)
    statements = parse(f"BEGIN_MODEL M\n{body}\nEND_MODEL\n").statements
    tally_structure(statements, executor)
    Interpreter(executor, diagnostics, prefix="TOY").run(statements)
    return executor, diagnostics


def test_a_toy_file_runs_on_values_objects_and_a_procedure() -> None:
    executor, diagnostics = run(
        "THING t;\nINTEGER n = 9, i = 0;\nREAL s[3];\n"
        "FOR (i = 1; i <= 3; i = i + 1)\n"
        "    s[i] = REAL(i) * 0.25;\n"
        "    IF (i > 1) THEN PAINT(thing = t, shade = s[i], status = n); END_IF\n"
        "END_FOR\n"
        "DELETE i;\n"
    )
    assert not diagnostics.items
    assert executor.things == {"t": [0.5, 0.75]}
    values = executor.session.values
    assert values.variables["s"] == (0.25, 0.5, 0.75)
    assert values.variables["n"] == 0  # the out-parameter, as for an accepted call
    assert "i" not in values
    assert not executor.tally.unknown
    assert executor.tally.counts["PAINT(shade)"] == 2


def test_a_bad_argument_refuses_the_call_and_keeps_the_out_parameter() -> None:
    executor, diagnostics = run(
        "THING t;\nINTEGER n = 9;\nPAINT(thing = t, shade = 1, status = n);\n"
        "PAINT(thing = t, colour = 0.5);\nPAINT(shade = 0.5);\n"
    )
    assert [d.code for d in diagnostics] == [
        "TOY_INTEGER_FOR_REAL",
        "TOY_UNKNOWN_ARGUMENT",
        "TOY_MISSING_ARGUMENT",
    ]
    assert executor.things == {"t": []}
    assert executor.session.values.variables["n"] == 9


def test_the_default_refusals_are_named() -> None:
    _, diagnostics = run(
        "GEOMETRY g;\nREPAINT(thing = t);\nTHING t;\nt.SHADE = 0.5;\n"
        "REAL x = 0.0;\nx = t.SHADE;\nx = MIX(a = 1.0);\nx = undeclared;\ny = 1.0;\n"
        'THING t;\nDELETE nothing;\nDELETE t[1];\nDEFINE X "1.0"\n'
    )
    assert [d.code for d in diagnostics] == [
        "TOY_GEOMETRY_STATEMENT",
        "TOY_UNKNOWN_PROCEDURE",
        "TOY_ATTRIBUTE_NOT_READ",
        "TOY_ATTRIBUTE_NOT_READ",
        "TOY_UNKNOWN_FUNCTION",
        "TOY_UNRESOLVED_VALUE",
        "TOY_UNDECLARED",
        "TOY_REDECLARED",
        "TOY_DELETE_UNKNOWN",
        "TOY_DELETE_ELEMENT",
        "TOY_DEFINE",
    ]


def test_values_keep_the_language_typing() -> None:
    executor, diagnostics = run(
        "REAL r;\nREAL q = 2.0;\nINTEGER k = 2;\nREAL v[2] = {1, 2};\n"
        "q = 7 * 1.0e5;\nq = k * 2.0;\nr = q + 1.0;\n"
    )
    assert [d.code for d in diagnostics] == ["TOY_VALUE_TYPE"] * 3
    values = executor.session.values.variables
    assert values["q"] == 2.0
    assert values["r"] == 3.0
    assert values["v"] == (0.0, 0.0)
    assert values["k"] == 2


def test_an_unassigned_value_is_refused_where_it_is_read() -> None:
    executor, diagnostics = run("REAL a;\nREAL b = 1.0;\nb = a + 1.0;\n")
    assert diagnostics.codes() == {"TOY_UNASSIGNED_VALUE"}
    assert executor.session.values.variables["b"] == 1.0
