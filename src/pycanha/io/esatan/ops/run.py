"""Run a model's operations blocks in ESATAN's order around pycanha's solvers.

:class:`OpsRun` runs ``$INITIAL`` once, then ``$EXECUTION``, whose ``CALL
SOLVFM`` solves the steady state with pycanha's steady solver and calls the
other blocks when ESATAN does (measured on a synthetic deck in ESATAN-TMS
2026):

* ``$VARIABLES1`` before the first iteration with ``LOOPCT`` 0, after each
  iteration with ``LOOPCT`` the number of iterations done, and once more
  after convergence;
* then ``$VARIABLES2`` once, after which ``STEPCT`` is one more;
* then ``$OUTPUTS`` once, unless ``OUTIME`` is ``'NONE'``.

The counters and times ``STEPCT``, ``LOOPCT``, ``TIMEO``, ``TIMEN`` and
``TIMEM`` start at 0, as ESATAN's do.  During the solution ``SOLVER`` is
``'SSTH'`` (steady state thermal) and ``MODULE`` the routine's name;
``SOLVER`` is blank again on exit.  ``NLOOP`` bounds the iterations and
``RELXCA`` is the convergence criterion, when the deck sets them.

The radiative exchange of pycanha's solver uses the network's
Stefan-Boltzmann constant.  With a pycanha-core whose model sets it
(``stefan_boltzmann``), the deck's ``STEFAN`` (or ESATAN's default
5.6686E-8) is set there; with an older core, a model with radiative
conductors whose ``STEFAN`` differs from the solver's CODATA value is refused
by name.  ``SLCRNC`` and the other solvers are refused by name for now.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .errors import OpsRuntimeError, OpsUnsupportedError
from .interpreter import Interpreter
from .library import Library, Routine
from .routines import default_library

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from ...diagnostics import DiagnosticCollector
    from . import ir
    from .entities import ThermalModelView
    from .ftypes import Value
    from .library import CallContext
    from .storage import CName, FArray, Ref

__all__ = ["OpsRun"]

#: pycanha-core's Stefan-Boltzmann constant [W m-2 K-4] (CODATA 2018).
SOLVER_STEFAN = 5.670374419e-8
#: ESATAN's STEFAN for a deck that does not set it.
DEFAULT_STEFAN = 5.6686e-8
_TRANSIENT_SOLVERS = ("SLCRNC", "SLFWBK", "SLFRWD", "SLGEAR", "SLGRDJ", "SOLCYC")
#: The counters and times ESATAN starts at 0.
_COUNTERS: dict[str, Value] = {"STEPCT": 0, "LOOPCT": 0, "TIMEO": 0.0, "TIMEN": 0.0, "TIMEM": 0.0}


class OpsRun:
    """The operations blocks of one model and the order ESATAN runs them in.

    ``blocks`` maps ``"$INITIAL"``, ``"$EXECUTION"``, ``"$VARIABLES1"``,
    ``"$VARIABLES2"`` and ``"$OUTPUTS"`` to parsed blocks (any may be left
    out).  ``trace``, when a list is given, receives one
    ``(block, STEPCT, LOOPCT)`` per block run.  ``stefan`` sets the solver's
    Stefan-Boltzmann constant; by default it is the model's
    ``stefan_boltzmann`` when the core has one.
    """

    def __init__(
        self,
        model: Any,
        view: ThermalModelView,
        blocks: Mapping[str, ir.Block],
        *,
        library: Library | None = None,
        diagnostics: DiagnosticCollector | None = None,
        genmor: Callable[[], None] | None = None,
        stefan: Callable[[float], None] | None = None,
        trace: list[tuple[str, int, int]] | None = None,
    ) -> None:
        self.model = model
        self.view = view
        self.blocks = dict(blocks)
        self.stefan = stefan if stefan is not None else _stefan_setter(model)
        self.trace = trace
        library = library if library is not None else default_library()
        library.register(Routine("SOLVFM", (), self._solvfm, doc="Steady state"), replace=True)
        for name in _TRANSIENT_SOLVERS:
            library.register(Routine(name, (), _not_yet(name)), replace=True)
        self.interpreter = Interpreter(
            view, library=library, diagnostics=diagnostics, genmor=genmor
        )

    def run(self) -> None:
        """``$INITIAL``, then ``$EXECUTION``."""
        for name, start in _COUNTERS.items():
            self.view.control.setdefault(name, start)
        self._block("$INITIAL")
        self._block("$EXECUTION")

    # -- the schedule ----------------------------------------------------------

    def _block(self, name: str) -> None:
        block = self.blocks.get(name)
        if self.trace is not None:
            self.trace.append((name, self._integer("STEPCT"), self._integer("LOOPCT")))
        if block is not None:
            self._set("OPBLOK", name.lstrip("$")[:10])
            self.interpreter.run(block)

    def _solvfm(self, context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
        del context, args
        self._check_stefan("SOLVFM")
        solver = _steady_solver(self.model)
        self._iteration_settings(solver)
        self._set("SOLVER", "SSTH")
        self._set("MODULE", "SOLVFM")
        self._set("LOOPCT", 0)
        self._block("$VARIABLES1")
        callbacks = self.model.callbacks
        previous = (callbacks.solver_loop, callbacks.active)
        done = 0

        def iteration(_context: object) -> None:
            # pycanha calls back after each iteration.
            nonlocal done
            done += 1
            self._set("LOOPCT", done)
            self._block("$VARIABLES1")

        callbacks.solver_loop = iteration
        callbacks.active = True
        try:
            solver.initialize()
            solver.solve()
            solver.deinitialize()
        finally:
            # The registry takes no None: an empty callable stands for "none".
            callbacks.solver_loop = previous[0] if previous[0] is not None else _nothing
            callbacks.active = previous[1]
        self._set("LOOPCT", done)
        self._block("$VARIABLES1")
        self._set("STEPCT", self._integer("STEPCT") + 1)
        self._block("$VARIABLES2")
        if str(self.view.control.get("OUTIME", "ALL")).strip().upper() != "NONE":
            self._block("$OUTPUTS")
        self._set("SOLVER", " ")

    def _iteration_settings(self, solver: Any) -> None:
        """``NLOOP`` and ``RELXCA`` of the deck, when it sets them."""
        control = self.view.control
        if control.get("NLOOP") is not None:
            solver.max_iterations = int(control["NLOOP"])
        if control.get("RELXCA") is not None:
            solver.tolerance = float(control["RELXCA"])

    def _check_stefan(self, routine: str) -> None:
        """Give the solver the deck's STEFAN, or refuse a radiative model it would change."""
        stefan = float(self.view.control.get("STEFAN", DEFAULT_STEFAN))
        if self.stefan is not None:
            self.stefan(stefan)
            return
        if self.view.couplings("GR") and abs(stefan - SOLVER_STEFAN) > 1e-12 * SOLVER_STEFAN:
            raise OpsUnsupportedError(
                f"{routine} with another Stefan-Boltzmann constant",
                f"the deck's STEFAN is {stefan}; the solver's is {SOLVER_STEFAN} and cannot be set",
            )

    # -- control constants -------------------------------------------------------

    def _set(self, name: str, value: Value) -> None:
        self.view.control[name] = value

    def _integer(self, name: str) -> int:
        return int(self.view.control.get(name, 0))


def _nothing(_context: object) -> None:
    """A solver callback that does nothing."""


def _stefan_setter(model: Any) -> Callable[[float], None] | None:
    """Set the model's Stefan-Boltzmann constant, for a core that holds one."""
    tmm = getattr(model, "tmm", model)
    if not hasattr(tmm, "stefan_boltzmann"):
        return None

    def set_constant(value: float) -> None:
        tmm.stefan_boltzmann = value

    return set_constant


def _steady_solver(model: Any) -> Any:
    """pycanha's steady solver, under the name of the core in use."""
    solvers = model.solvers
    found = getattr(solvers, "sslu", None)
    if found is None:
        steady = getattr(solvers, "steady", None)
        found = getattr(steady, "steady_state", None)
    if found is None:  # pragma: no cover - every core so far has one of them
        raise OpsRuntimeError("no steady solver found on the model", code="OPS_SOLVER")
    return found


def _not_yet(name: str) -> Callable[[CallContext, Sequence[Ref | FArray | CName]], None]:
    def run(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
        del context, args
        raise OpsUnsupportedError(
            f"{name} solution",
            f"{name}: the transient schedule is not run by pycanha yet",
            code="OPS_UNSUPPORTED_ROUTINE",
        )

    return run
