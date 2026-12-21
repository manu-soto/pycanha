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

``CALL SLCRNC`` runs the transient from ``TIMEO`` to ``TIMEND`` in steps of
``DTIMEI`` with pycanha's Crank-Nicolson solver, in one run of it (a node
status changed between steps starts it again from there), and calls the
blocks from its callbacks in ESATAN-TMS's order:

* ``$VARIABLES1`` once with ``TIMEN`` a step on, then ``$OUTPUTS`` at the
  start (``TIMEN`` = ``TIMEO``);
* per step, ``$VARIABLES1`` at the start temperatures (``LOOPCT`` 0,
  ``TIMEM`` the step's start), then before the first two iterations of the
  step's end (``LOOPCT`` 1 and 2, ``TIMEM`` the step's end) or before every
  one with ``METHOD = 2``; ``$VARIABLES2`` once the step has converged, with
  ``LOOPCT`` its iterations and ``STEPCT`` one more; ``$OUTPUTS`` every
  ``OUTINT`` and at the end.

When the core's Crank-Nicolson offers ESATAN's point iteration
(``iteration_method``), SLCRNC uses it: the core takes ESATAN's forward step
and sweeps the nodes one by one as ESATAN does, so ``$VARIABLES1`` sees
ESATAN's iterates and a step takes ESATAN's number of iterations.  Where the
core can pause the model's formulas (``formula_iterations``), they run when
ESATAN refreshes temperature-dependent data: with ``$VARIABLES1``, at the
start of a step and before its first two iterations, or before every
iteration with ``METHOD = 2``.  With the
direct solve, the iterations start, as ESATAN's do, from its forward step
(:mod:`.forward`; ``forward_step=False`` starts them from the step's start
temperatures), and from ``LOOPCT`` 2 on the temperatures ``$VARIABLES1``
sees and the number of iterations are the direct solve's own; the converged
temperatures of each step are what both compute.  A time step that
would change (one that does not divide ``OUTINT`` and the run, or lies
outside ``DTMIN`` .. ``DTMAX``; ``DTPMAX``, ``DTROCA``, ``ARITH`` set),
``METHOD`` other than 0 and 2, and a node status changed during the
iterations of a step are refused by name.

``DAMPT`` damps, in ESATAN, each node's change in the iterations of a step
after the forward one; what the iterations converge to does not depend on
it.  pycanha's direct solve converges without it, and the core's point
iteration has no damping, so with ``DAMPT`` set SLCRNC solves its steps
directly and says so (``OPS_DAMPT``): the iterates ``$VARIABLES1`` sees after
the forward step and ``LOOPCT`` are then the direct solve's own.  A ``DAMPT``
outside (0, 2] is refused by name.

The counters and times ``STEPCT``, ``LOOPCT``, ``TIMEO``, ``TIMEN`` and
``TIMEM`` start at 0, as ESATAN's do.  During a solution ``SOLVER`` is
``'SSTH'`` (steady state thermal) or ``'TRTH'`` (transient thermal) and
``MODULE`` the routine's name; ``SOLVER`` is blank again on exit.  ``NLOOP``
bounds the iterations and ``RELXCA`` is the convergence criterion, when the
deck sets them.

The radiative exchange of pycanha's solver uses the network's
Stefan-Boltzmann constant.  With a pycanha-core whose model sets it
(``stefan_boltzmann``), the deck's ``STEFAN`` (or ESATAN's default
5.6686E-8) is set there; with an older core, a model with radiative
conductors whose ``STEFAN`` differs from the solver's CODATA value is refused
by name.  The other transient solvers are refused by name for now.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pycanha_core as pcc

from .errors import OpsRuntimeError, OpsUnsupportedError
from .forward import ForwardStep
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
_TRANSIENT_SOLVERS = ("SLFWBK", "SLFRWD", "SLGEAR", "SLGRDJ", "SOLCYC")
#: How SLCRNC iterates a step: ESATAN's point iteration when the core has it, or the direct solve.
_ITERATIONS = frozenset({"esatan", "direct"})
#: SLCRNC's time-step controls and the value that leaves a fixed step alone.
_STEP_CONTROLS = {"ARITH": 0.0, "DTPMAX": 1.0e10, "DTROCA": 1.0e10}
#: Relative tolerance of the time step dividing the output interval and the run.
_STEP_TOLERANCE = 1e-9
#: The counters and times ESATAN starts at 0.
_COUNTERS: dict[str, Value] = {"STEPCT": 0, "LOOPCT": 0, "TIMEO": 0.0, "TIMEN": 0.0, "TIMEM": 0.0}


class OpsRun:
    """The operations blocks of one model and the order ESATAN runs them in.

    ``blocks`` maps ``"$INITIAL"``, ``"$EXECUTION"``, ``"$VARIABLES1"``,
    ``"$VARIABLES2"`` and ``"$OUTPUTS"`` to parsed blocks (any may be left
    out).  ``trace``, when a list is given, receives one
    ``(block, STEPCT, LOOPCT)`` per block run.  ``stefan`` sets the solver's
    Stefan-Boltzmann constant; by default it is the model's
    ``stefan_boltzmann`` when the core has one.  ``iteration`` chooses how a
    transient step is iterated: ``"esatan"`` (the default) uses ESATAN's
    point iteration when the core's Crank-Nicolson offers it, and otherwise
    the direct solve; ``"direct"`` always the direct solve.  With the direct
    solve, ``forward_step`` starts the iterations from ESATAN's forward step.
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
        forward_step: bool = True,
        iteration: str = "esatan",
    ) -> None:
        if iteration not in _ITERATIONS:
            msg = f"iteration must be one of {sorted(_ITERATIONS)}, not {iteration!r}"
            raise ValueError(msg)
        self.iteration = iteration
        self.model = model
        self.view = view
        self.blocks = dict(blocks)
        self.stefan = stefan if stefan is not None else _stefan_setter(model)
        self.trace = trace
        self.forward_step = forward_step
        self._progress: _Progress | None = None
        self._forward = ForwardStep()
        self._point_iteration = False
        self._dampt_noted: set[float] = set()
        library = library if library is not None else default_library()
        library.register(Routine("SOLVFM", (), self._solvfm, doc="Steady state"), replace=True)
        library.register(Routine("SLCRNC", (), self._slcrnc, doc="Crank-Nicolson"), replace=True)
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
        self._outputs()
        self._set("SOLVER", " ")

    def _iteration_settings(self, solver: Any) -> None:
        """``NLOOP`` and ``RELXCA`` of the deck, when it sets them."""
        control = self.view.control
        if control.get("NLOOP") is not None:
            solver.max_iterations = int(control["NLOOP"])
        if control.get("RELXCA") is not None:
            solver.tolerance = float(control["RELXCA"])

    def _damping(self, solver: Any) -> None:
        """``DAMPT`` of the deck: the steps are solved directly, which converges without it."""
        dampt = float(self.view.control.get("DAMPT", 1.0))
        if dampt == 1.0:
            return
        if not 0.0 < dampt <= 2.0:
            raise OpsUnsupportedError(
                "SLCRNC with DAMPT outside (0, 2]", f"DAMPT = {dampt} is not run here"
            )
        if self._point_iteration:
            self._point_iteration = _choose_iteration(solver, esatan=False)
        if dampt not in self._dampt_noted:
            self._dampt_noted.add(dampt)
            self.interpreter.diagnostics.info(
                "OPS_DAMPT",
                f"DAMPT = {dampt}: SLCRNC solves its steps directly, undamped; the damping does "
                "not change what a step converges to, but the iterates $VARIABLES1 sees after "
                "the forward step and LOOPCT are not those of a damped iteration",
            )

    def _slcrnc(self, context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
        del context, args
        start, step, steps, per_output = self._time_steps()
        grid = _Grid(start, step, steps, per_output, self._integer("METHOD") == 2)
        self._check_stefan("SLCRNC")
        solver = _transient_solver(self.model)
        self._iteration_settings(solver)
        self._point_iteration = _choose_iteration(solver, esatan=self.iteration == "esatan")
        self._damping(solver)
        _schedule_formulas(solver, every_iteration=grid.every_iteration)
        self._set("SOLVER", "TRTH")
        self._set("MODULE", "SLCRNC")
        self._set("DTIMEU", step)
        # The first call: $VARIABLES1 with TIMEN a step on, then the outputs at the start.
        self._set("TIMEO", start)
        self._set("TIMEN", start + step)
        self._set("TIMEM", start)
        self._block("$VARIABLES1")
        self._set("TIMEN", start)
        self._outputs()
        first, forward_done = 0, False
        while True:
            try:
                self._solve_from(solver, grid, first, forward_done)
                break
            except _Restart as restart:  # a node status changed between two steps
                first, forward_done = restart.step, restart.forward_done
        self._set("SOLVER", " ")

    def _time_steps(self) -> tuple[float, float, int, int]:
        """TIMEO, DTIMEI, the number of steps and of steps per output interval."""
        control = self.view.control
        for name in ("TIMEND", "DTIMEI", "OUTINT"):
            if control.get(name) is None:
                msg = f"SLCRNC needs the control constant {name}"
                raise OpsRuntimeError(msg, code="OPS_CONTROL")
        for name, unchanged in _STEP_CONTROLS.items():
            if control.get(name) is not None and float(control[name]) != unchanged:
                raise OpsUnsupportedError(
                    f"SLCRNC with {name} set",
                    f"{name} = {control[name]}: SLCRNC runs a fixed time step here",
                )
        method = self._integer("METHOD")
        if method not in (0, 2):
            raise OpsUnsupportedError(
                "SLCRNC with METHOD other than 0 or 2", f"METHOD = {method} is not run here"
            )
        start = float(control.get("TIMEO", 0.0))
        step, interval = float(control["DTIMEI"]), float(control["OUTINT"])
        duration = float(control["TIMEND"]) - start
        if step <= 0.0 or interval <= 0.0 or duration <= 0.0:
            msg = f"SLCRNC from {start} to {control['TIMEND']}, DTIMEI {step}, OUTINT {interval}"
            raise OpsRuntimeError(msg, code="OPS_CONTROL")
        limits = (float(control.get("DTMIN", 0.0)), float(control.get("DTMAX", 1.0e10)))
        steps, per_output = round(duration / step), round(interval / step)
        divides = all(
            n >= 1 and abs(n * step - span) <= _STEP_TOLERANCE * span
            for n, span in ((steps, duration), (per_output, interval))
        )
        if not divides or not limits[0] <= step <= limits[1]:
            raise OpsUnsupportedError(
                "SLCRNC with a time step that changes",
                f"DTIMEI {step} does not divide OUTINT {interval} and the run of {duration}, "
                f"or lies outside DTMIN .. DTMAX {limits}: the step would change",
            )
        return start, step, steps, per_output

    def _solve_from(self, solver: Any, grid: _Grid, first: int, forward_done: bool) -> None:
        """Solve steps ``first`` .. the last in one run of the solver.

        pycanha calls ``solver_loop`` once at the start, once before each step
        (at the start temperatures: the forward step) and before each
        iteration of the step's end, which ``time_change`` opens; the blocks
        run from those callbacks.  A node status changed between steps
        restarts the solver there (``_Restart``); one changed during a step's
        iterations is refused.
        """
        callbacks = self.model.callbacks
        saved = (
            callbacks.solver_loop,
            callbacks.time_change,
            callbacks.after_timestep,
            callbacks.active,
        )
        progress = _Progress(grid, _structure(self.model), "start", first, skip=forward_done)
        self._progress = progress
        callbacks.solver_loop = self._on_loop
        callbacks.time_change = self._on_time_change
        callbacks.after_timestep = self._on_step_end
        callbacks.active = True
        try:
            start = grid.times(first)[0]
            solver.set_simulation_time(start, grid.end, grid.step, grid.end - start)
            solver.initialize()
            solver.solve()
        except _Restart:
            raise
        except Exception:
            if not progress.moved:
                raise
            # The core stops a step whose network changed under it.
        finally:
            solver.deinitialize()
            callbacks.solver_loop = saved[0] if saved[0] is not None else _nothing
            callbacks.time_change = saved[1] if saved[1] is not None else _nothing
            callbacks.after_timestep = saved[2] if saved[2] is not None else _nothing
            callbacks.active = saved[3]
        if progress.moved:
            old, new = grid.times(progress.step)
            raise OpsUnsupportedError(
                "node status changed during the iterations of a time step",
                f"the step from {old} to {new} cannot change its network as it is solved",
            )
        if progress.step != grid.steps:  # pragma: no cover - every core so far calls back
            msg = "the transient solver did not report every step"
            raise OpsRuntimeError(msg, code="OPS_SOLVER")

    def _current(self) -> _Progress:
        if self._progress is None:  # pragma: no cover - the callbacks are set with it
            raise OpsRuntimeError("no transient run in progress", code="OPS_SOLVER")
        return self._progress

    def _on_loop(self, _context: object) -> None:
        progress = self._current()
        if progress.phase == "start":
            progress.phase = "between"
        elif progress.phase == "between":
            progress.phase = "forward"
            if progress.skip:  # run before the restart
                progress.skip = False
                return
            old, new = progress.grid.times(progress.step)
            for name, value in (("TIMEO", old), ("TIMEN", new), ("TIMEM", old)):
                self._set(name, value)
            self._set("LOOPCT", 0)
            self._block("$VARIABLES1")  # the forward step, at the start temperatures
            if _structure(self.model) != progress.structure:
                raise _Restart(progress.step, forward_done=True)
        elif progress.phase == "backward":
            progress.iterations += 1
            self._set("LOOPCT", progress.iterations)
            # The core's point iteration takes the forward step itself.
            if progress.iterations == 1 and self.forward_step and not self._point_iteration:
                self._forward.apply(self.model, self.view, progress.grid.step)
            if progress.grid.every_iteration or progress.iterations <= 2:
                self._block("$VARIABLES1")
                progress.moved = progress.moved or _structure(self.model) != progress.structure

    def _on_time_change(self, context: Any) -> None:
        progress = self._current()
        old, new = progress.grid.times(progress.step)
        if progress.phase == "forward" and float(context.time) > old:
            progress.phase = "backward"
            progress.iterations = 0
            self._set("TIMEM", new)

    def _on_step_end(self, _context: object) -> None:
        progress = self._current()
        step = progress.step
        self._set("LOOPCT", progress.iterations)
        self._set("STEPCT", self._integer("STEPCT") + 1)
        self._block("$VARIABLES2")
        if progress.grid.output_after(step):
            self._outputs()
        progress.step, progress.phase = step + 1, "between"
        if _structure(self.model) != progress.structure and step + 1 < progress.grid.steps:
            raise _Restart(step + 1, forward_done=False)

    def _outputs(self) -> None:
        if str(self.view.control.get("OUTIME", "ALL")).strip().upper() != "NONE":
            self._block("$OUTPUTS")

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


@dataclass(frozen=True)
class _Grid:
    """SLCRNC's fixed time steps: step ``k`` runs from ``start + k * step``."""

    start: float
    step: float
    steps: int
    per_output: int
    every_iteration: bool

    @property
    def end(self) -> float:
        return self.start + self.steps * self.step

    def times(self, k: int) -> tuple[float, float]:
        return self.start + k * self.step, self.start + (k + 1) * self.step

    def output_after(self, k: int) -> bool:
        return (k + 1) % self.per_output == 0 or k + 1 == self.steps


@dataclass
class _Progress:
    """Where the callbacks of one solver run are: ``phase`` of step ``step``.

    ``structure`` is the network's structure when the run started; ``skip``
    marks a forward step already run before a restart; ``moved`` a status
    changed during a step's iterations.
    """

    grid: _Grid
    structure: object
    phase: str
    step: int
    iterations: int = 0
    skip: bool = False
    moved: bool = False


class _Restart(Exception):  # noqa: N818 - control flow, not an error
    """The network's structure changed between steps: solve again from ``step``."""

    def __init__(self, step: int, *, forward_done: bool) -> None:
        super().__init__(step)
        self.step = step
        self.forward_done = forward_done


def _nothing(_context: object) -> None:
    """A solver callback that does nothing."""


def _structure(model: Any) -> object:
    """The model's structure versions, which a change of node status moves."""
    tmm = getattr(model, "tmm", model)
    versions = getattr(tmm, "structure_versions", None)
    return versions() if callable(versions) else None


def _schedule_formulas(solver: Any, *, every_iteration: bool) -> None:
    """Refresh temperature-dependent data when ESATAN does, for a core that can pause it.

    ESATAN refreshes it with $VARIABLES1: at the start of a step and before
    its first two iterations, or before every iteration with METHOD = 2.
    The core's ``formula_iterations`` is the number of iterations before
    which the formulas run, 0 for all of them.
    """
    if hasattr(solver, "formula_iterations"):
        solver.formula_iterations = 0 if every_iteration else 2


def _choose_iteration(solver: Any, *, esatan: bool) -> bool:
    """Set the Crank-Nicolson iteration; True when it is ESATAN's point iteration.

    A core without the setting ``iteration_method`` has only the direct solve.
    """
    methods = getattr(getattr(pcc, "solvers", None), "IterationMethod", None)
    if methods is None or not hasattr(solver, "iteration_method"):
        return False
    solver.iteration_method = methods.ESATAN if esatan else methods.DIRECT
    return esatan


def _transient_solver(model: Any) -> Any:
    """pycanha's Crank-Nicolson solver, under the name of the core in use."""
    solvers = model.solvers
    found = getattr(solvers, "tscnrlds", None)
    if found is None:
        transient = getattr(solvers, "transient", None)
        found = getattr(transient, "crank_nicolson", None)
    if found is None:  # pragma: no cover - every core so far has one of them
        raise OpsRuntimeError("no Crank-Nicolson solver found on the model", code="OPS_SOLVER")
    return found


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
