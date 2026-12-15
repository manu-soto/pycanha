"""Small library functions: ``ADIMVL``, ``SUBMOD``, ``ZDAYDT`` and ``ZDAYTM``.

* ``ADIMVL(ARRAY, N)`` is the extent of the array's ``N``-th dimension.  As in
  ESATAN-TMS, ``N`` past the array's rank gives 0 with a warning (ESATAN
  reports a failure and goes on), and ``N`` below 1 gives 0 silently.
* ``SUBMOD(ATTRIB)`` names the current (sub)model.  pycanha models have no
  submodels, so ``'ALL'``, ``'ROOT'``, ``'SUBMODEL'`` and a blank or empty flag
  all give the model's name (the view's ``name``).  The flag is compared as
  ESATAN-TMS compares it: case and leading blanks count, trailing blanks do
  not; any other flag gives the text ``'SUBMOD: Invalid argument ATTRIB'``,
  without a message.
* ``ZDAYDT()`` is today's date as ``15 December 2026`` (CHARACTER*17, the
  day in two columns) and ``ZDAYTM()`` the time of day as ``03:32:22``
  (CHARACTER*8), both local time.  A day below 10 is written ``' 5'``: the
  width follows from the 17 characters of the longest date, not from a
  measurement.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from .errors import OpsRuntimeError, OpsUnsupportedError
from .ftypes import FType
from .library import Param, Routine
from .storage import FArray, Ref

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .ftypes import Value
    from .library import CallContext
    from .storage import CName

__all__ = ["ROUTINES", "now"]

_MONTHS = (
    *("January", "February", "March", "April", "May", "June", "July"),
    *("August", "September", "October", "November", "December"),
)
_SUBMOD_FLAGS = frozenset({"ALL", "ROOT", "SUBMODEL", ""})
_SUBMOD_INVALID = "SUBMOD: Invalid argument ATTRIB"


def now() -> datetime:
    """The local date and time (a test may replace this function)."""
    return datetime.now(tz=UTC).astimezone()


def _adimvl(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    array, which = args
    if not isinstance(array, FArray) or not isinstance(which, Ref):  # pragma: no cover
        raise OpsRuntimeError("ADIMVL needs an array and a dimension number")
    dimension = int(which.get())
    if dimension < 1:
        return 0
    if dimension > len(array.shape):
        context.warn(
            "OPS_ARRAY_DIMENSION",
            f"{array.name} has {len(array.shape)} dimensions, not {dimension}: 0",
        )
        return 0
    return array.shape[dimension - 1]


def _submod(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    flag = args[0]
    if not isinstance(flag, Ref):  # pragma: no cover - the parameter types are checked first
        raise OpsRuntimeError("SUBMOD needs a flag")
    if str(flag.get()).rstrip() not in _SUBMOD_FLAGS:
        return _SUBMOD_INVALID
    name = getattr(context.model, "name", None)
    if not isinstance(name, str) or not name:
        raise OpsUnsupportedError(
            "SUBMOD without a model name", "SUBMOD needs a model view that has a name"
        )
    return name


def _zdaydt(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    del context, args
    today = now()
    return f"{today.day:2d} {_MONTHS[today.month - 1]} {today.year}"


def _zdaytm(context: CallContext, args: Sequence[Ref | FArray | CName]) -> Value:
    del context, args
    return now().strftime("%H:%M:%S")


_C, _I = FType.CHARACTER, FType.INTEGER

#: The small functions, for :func:`~.routines.default_library`.
ROUTINES = (
    Routine("ADIMVL", (Param.ARRAY, _I), _adimvl, result=_I, doc="Extent of a dimension"),
    Routine("SUBMOD", (_C,), _submod, result=_C, doc="Name of the current model"),
    Routine("ZDAYDT", (), _zdaydt, result=_C, doc="Today's date"),
    Routine("ZDAYTM", (), _zdaytm, result=_C, doc="Time of day"),
)
