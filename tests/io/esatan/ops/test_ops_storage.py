"""Places a statement reads and writes: variables, array elements, substrings."""

from __future__ import annotations

import pytest

from pycanha.io.esatan.ops import OpsRuntimeError
from pycanha.io.esatan.ops.ftypes import FType
from pycanha.io.esatan.ops.storage import Constant, FArray, Substring, Variable


def test_arrays_are_column_major_with_their_bounds() -> None:
    # A(0:1, 3): A(0,1), A(1,1), A(0,2), A(1,2), A(0,3), A(1,3) in storage order.
    array = FArray("A", FType.INTEGER, [(0, 1), (1, 3)], [1, 2, 3, 4, 5, 6])
    assert array.shape == (2, 3)
    assert array.element([1, 2]).get() == 4
    assert array.element([0, 3]).get() == 5
    array.element([0, 1]).set(7.9)
    assert array.values[0] == 7
    with pytest.raises(OpsRuntimeError) as caught:
        array.element([2, 1])
    assert caught.value.code == "OPS_ARRAY_BOUNDS"


def test_undefined_values_are_errors() -> None:
    with pytest.raises(OpsRuntimeError, match="before it is given a value"):
        Variable("X", FType.DOUBLE).get()
    with pytest.raises(OpsRuntimeError, match="has no value"):
        FArray("V", FType.DOUBLE, [(1, 2)]).defined_values()


def test_substrings_read_and_write_in_place() -> None:
    mode = Variable("MODE", FType.CHARACTER, 6)
    mode.set("Cold")
    assert mode.get() == "Cold  "
    piece = Substring(mode, 2, 3)
    assert piece.get() == "ol"
    piece.set("ABC")
    assert mode.get() == "CABd  "
    with pytest.raises(OpsRuntimeError):
        Substring(mode, 5, 9)


def test_constants_are_read_only() -> None:
    with pytest.raises(OpsRuntimeError) as caught:
        Constant(1.0, FType.DOUBLE).set(2.0)
    assert caught.value.code == "OPS_READ_ONLY"


def test_what_is_derived_from_an_array_is_kept_until_an_element_is_set() -> None:
    array = FArray("V", FType.DOUBLE, [(1, 3)], [1.0, 2.0, 3.0])
    calls: list[int] = []

    def total(of: FArray) -> float:
        calls.append(1)
        return sum(float(v) for v in of.defined_values())

    assert [array.derived(total), array.derived(total)] == [6.0, 6.0]
    assert len(calls) == 1
    array.element([2]).set(5.0)
    assert [array.derived(total), array.derived(total)] == [9.0, 9.0]
    assert len(calls) == 2
