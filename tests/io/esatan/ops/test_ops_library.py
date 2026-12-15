"""Library routines called from operations blocks: the extension point."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha.io.esatan.lang.diagnostics import DiagnosticCollector
from pycanha.io.esatan.ops import OpsRuntimeError, OpsUnsupportedError
from pycanha.io.esatan.ops.ftypes import FType
from pycanha.io.esatan.ops.library import Library, Param, Routine
from pycanha.io.esatan.ops.storage import CName, FArray, Ref

from .blocks import Constants, run_block

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pycanha.io.esatan.ops.ftypes import Value
    from pycanha.io.esatan.ops.library import CallContext


def _twice(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    del context
    (x,) = args
    assert isinstance(x, Ref)
    return 2.0 * float(x.get())


def _store(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
    target, value, where = args
    assert isinstance(target, Ref)
    assert isinstance(value, Ref)
    assert where == CName("CURRENT")
    context.warn("TEST_STORE", "stored")
    context.note("TEST_NOTE", "noted")
    target.set(value.get())


def _library() -> Library:
    double = FType.DOUBLE
    return Library(
        [
            Routine("TWICE", (double,), _twice, result=double),
            Routine("STORE", (Param.ANY, double, Param.CNAME), _store),
        ]
    )


def test_the_registry() -> None:
    library = _library()
    assert library.names() == ["STORE", "TWICE"]
    assert "twice" in library
    assert library.get("Store") is not None
    with pytest.raises(ValueError, match="already registered"):
        library.register(Routine("TWICE", (), _twice, result=FType.DOUBLE))
    copy = library.copy()
    copy.register(Routine("TWICE", (), _twice, result=FType.DOUBLE), replace=True)
    assert library.get("TWICE") != copy.get("TWICE")


def test_routines_get_their_arguments_by_reference() -> None:
    m = Constants(X=0.0, K=0)
    interpreter = run_block(
        m,
        "CALL STORE(X, TWICE(1.5D0), CURRENT)",
        "CALL STORE(K, 2.5D0, CURRENT)",
        library=_library(),
    )
    assert m["X"] == 3.0
    assert m["K"] == 2
    severities = {d.code: d.severity.value for d in interpreter.diagnostics.items}
    assert (severities["TEST_STORE"], severities["TEST_NOTE"]) == ("warning", "info")


def test_an_output_argument_may_be_a_new_local() -> None:
    m = Constants(X=0.0)
    run_block(m, "CALL STORE(Y, 4.0D0, CURRENT)", "X = Y", library=_library())
    assert m["X"] == 4.0


def test_a_real_literal_for_a_double_parameter_is_refused_or_converted() -> None:
    m = Constants(X=0.0)
    with pytest.raises(OpsUnsupportedError) as caught:
        run_block(m, "X = TWICE(1.5)", library=_library())
    assert caught.value.construct == "REAL argument for a DOUBLE PRECISION parameter"
    diagnostics = DiagnosticCollector()
    run_block(
        m,
        "X = TWICE(0.1)",
        library=_library(),
        argument_mismatch="convert",
        diagnostics=diagnostics,
    )
    assert m["X"] == 2 * 0.10000000149011612
    assert diagnostics.codes() == {"OPS_ARGUMENT_CONVERTED"}


@pytest.mark.parametrize(
    ("statement", "code"),
    [
        ("CALL NOSUCH(1)", "OPS_UNKNOWN_ROUTINE"),
        ("X = NOSUCH(1)", "OPS_UNKNOWN_NAME"),
        ("CALL TWICE(1.0D0)", "OPS_CALL"),
        ("X = TWICE(1.0D0, 2.0D0)", "OPS_CALL"),
        ("CALL STORE(X, 1.0D0, 'CURRENT')", "OPS_CALL"),
        ("CALL STORE(X, 'A', CURRENT)", "OPS_CALL"),
    ],
)
def test_call_errors(statement: str, code: str) -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        run_block(Constants(X=0.0), statement, library=_library())
    assert caught.value.code == code
