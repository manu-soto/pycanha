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

``CALL SLCRNC`` runs the transient from ``TIMEO`` to ``TIMEND`` with
pycanha's Crank-Nicolson solver, in the steps ESATAN-TMS takes: every output
time ``TIMEO + k OUTINT`` and ``TIMEND`` end a step, and from one to the next
the steps are ``DTIMEI`` while at least two of them remain, the rest one step
when it is not longer than ``DTIMEI`` and two equal steps when it is.  A run
of 5427.5 s in steps of 10 s with an output every 60 s ends 5410, 5418.75,
5427.5; an output interval of 150 s in steps of 100 s is solved in steps of
75 s.  ``DTIMEU`` is the length of the step under way.
The solver takes the steps in one run where its own
rule (the same one without the output times) gives them, and in one run per
stretch where it does not; a node status changed between steps starts it
again from there.  It calls the blocks from its callbacks in ESATAN-TMS's
order:

* ``$VARIABLES1`` once with ``TIMEN`` a step on, then ``$OUTPUTS`` at the
  start (``TIMEN`` = ``TIMEO``);
* per step, ``$VARIABLES1`` at the start temperatures (``LOOPCT`` 0,
  ``TIMEM`` the step's start), then before the first two iterations of the
  step's end (``LOOPCT`` 1 and 2, ``TIMEM`` the step's end) or before every
  one with ``METHOD = 2``; ``$VARIABLES2`` once the step has converged, with
  ``LOOPCT`` its iterations and ``STEPCT`` one more; ``$OUTPUTS`` after the
  steps that end at an output time or at ``TIMEND``.

Each ``$VARIABLES1`` runs for every model, the submodels first, and ends with
the expressions of that model's data blocks, unless it says ``GENMOR`` before
(:mod:`.data_blocks`).

When the core's Crank-Nicolson offers ESATAN's point iteration
(``iteration_method``), SLCRNC uses it: the core takes ESATAN's forward step
and sweeps the nodes one by one as ESATAN does, so ``$VARIABLES1`` sees
ESATAN's iterates and a step takes ESATAN's number of iterations.  Where the
core can pause the model's formulas (``formula_iterations``), they run when
ESATAN refreshes temperature-dependent data: with ``$VARIABLES1``, at the
start of a step and before its first two iterations, or before every
iteration with ``METHOD = 2``.  With the direct solve they run before every
iteration: its iterations go farther than a sweep, and data left at those of
the second are not the step's.  Those iterations start, as ESATAN's do, from
its forward step (:mod:`.forward`; ``forward_step=False`` starts them from the
step's start temperatures), and from ``LOOPCT`` 2 on the temperatures ``$VARIABLES1``
sees and the number of iterations are the direct solve's own; the converged
temperatures of each step are what both compute.  A time step that
would change otherwise (``DTIMEI`` outside ``DTMIN`` .. ``DTMAX``;
``DTPMAX``, ``DTROCA``, ``ARITH`` set), ``METHOD`` other than 0
and 2, a solver whose steps end elsewhere, and a node status changed during
the iterations of a step are refused by name.

``DAMPT`` damps, in ESATAN, each node's change in the iterations of a step
after the forward one; what the iterations converge to does not depend on
it.  pycanha's direct solve converges without it, and the core's point
iteration has no damping, so with ``DAMPT`` set SLCRNC solves its steps
directly and says so (``OPS_DAMPT``): the iterates ``$VARIABLES1`` sees after
the forward step and ``LOOPCT`` are then the direct solve's own, and the power
of a heater that follows a temperature is that of the converged step instead of
the second iterate's (a warning, ``OPS_DAMPT_HEATER``).  A ``DAMPT`` outside
(0, 2] is refused by name.

The counters and times ``STEPCT``, ``LOOPCT``, ``TIMEO``, ``TIMEN`` and
``TIMEM`` start at 0, as ESATAN's do.  SLCRNC leaves ``TIMEO`` at the time it
reached, so a second one goes on from there.  During a solution ``SOLVER`` is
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

The model's native heaters (``HEATER_DEFINE``, :mod:`.heaters`) are evaluated
by the solver in its own calls, in a step those before its first two
iterations (every one with ``METHOD = 2``); before the ``$VARIABLES1`` calls the run makes
itself (the first of a solution, the last of a steady state) the run evaluates
them, as ESATAN does at the top of every ``$VARIABLES1``.  The power a heater
keeps after the second iteration is the same for both solves only if it does
not depend on temperature; a model with a proportional or a PID heater, or one
whose load follows its node's temperature, is therefore iterated as ESATAN
does whatever ``iteration`` says (``OPS_HEATER_ITERATION``).  A heater reads
its arrays again when a block has changed them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import pycanha_core as pcc

from . import ir
from .data_blocks import DataBlockFormulas
from .errors import OpsRuntimeError, OpsUnsupportedError
from .forward import ForwardStep
from .heaters import power_follows_temperature, read_arrays_again
from .interpreter import Interpreter
from .library import Library, Routine
from .routines import default_library

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from ...diagnostics import DiagnosticCollector
    from .entities import ThermalModelView
    from .ftypes import Value
    from .library import CallContext
    from .output import Output
    from .storage import CName, FArray, Ref

__all__ = [
    "TIME_CONTROLS",
    "TRANSIENT_SOLVERS_REFUSED",
    "OpsRun",
    "damping",
    "refused_control",
    "refused_solver",
    "time_step",
]

#: pycanha-core's Stefan-Boltzmann constant [W m-2 K-4] (CODATA 2018).
SOLVER_STEFAN = 5.670374419e-8
#: ESATAN's STEFAN for a deck that does not set it.
DEFAULT_STEFAN = 5.6686e-8
#: The transient solvers registered only to be refused by name.
TRANSIENT_SOLVERS_REFUSED = ("SLFWBK", "SLFRWD", "SLGEAR", "SLGRDJ", "SOLCYC")
#: How SLCRNC iterates a step: ESATAN's point iteration when the core has it, or the direct solve.
_ITERATIONS = frozenset({"esatan", "direct"})
#: SLCRNC's time-step controls and the value that leaves a fixed step alone.
_STEP_CONTROLS = {"ARITH": 0.0, "DTPMAX": 1.0e10, "DTROCA": 1.0e10}
#: The control constants :func:`time_step` needs, and those it reads.
_TIMES_NEEDED = ("TIMEND", "DTIMEI")
TIME_CONTROLS = frozenset({*_TIMES_NEEDED, "OUTINT", "TIMEO", "DTMIN", "DTMAX"})
#: Relative tolerance of the time step dividing the output interval and the run.
_STEP_TOLERANCE = 1e-9
#: The counters and times ESATAN starts at 0.
_COUNTERS: dict[str, Value] = {"STEPCT": 0, "LOOPCT": 0, "TIMEO": 0.0, "TIMEN": 0.0, "TIMEM": 0.0}


def refused_control(name: str, value: Value) -> OpsUnsupportedError | None:
    """Why SLCRNC does not run here with the control constant ``name`` at ``value``, if so."""
    unchanged = _STEP_CONTROLS.get(name)
    if unchanged is not None and float(value) != unchanged:
        return OpsUnsupportedError(
            f"SLCRNC with {name} set",
            f"{name} = {value}: SLCRNC runs a fixed time step here",
        )
    if name == "METHOD" and int(value) not in (0, 2):
        return OpsUnsupportedError(
            "SLCRNC with METHOD other than 0 or 2", f"METHOD = {int(value)} is not run here"
        )
    return None


def time_step(control: Mapping[str, Value]) -> tuple[float, float, float, float]:
    """SLCRNC's start, end, step and output interval; an error when it cannot run with them.

    Without ``OUTINT`` the outputs are those of the start and the end.
    """
    for name in _TIMES_NEEDED:
        if control.get(name) is None:
            msg = f"SLCRNC needs the control constant {name}"
            raise OpsRuntimeError(msg, code="OPS_CONTROL")
    start, end = float(control.get("TIMEO", 0.0)), float(control["TIMEND"])
    step, interval = float(control["DTIMEI"]), float(control.get("OUTINT", end - start))
    if step <= 0.0 or interval <= 0.0 or end - start <= 0.0:
        msg = f"SLCRNC from {start} to {end}, DTIMEI {step}, OUTINT {interval}"
        raise OpsRuntimeError(msg, code="OPS_CONTROL")
    limits = (float(control.get("DTMIN", 0.0)), float(control.get("DTMAX", 1.0e10)))
    if not limits[0] <= step <= limits[1]:
        raise OpsUnsupportedError(
            "SLCRNC with a time step that changes",
            f"DTIMEI {step} lies outside DTMIN .. DTMAX {limits}: the step would change",
        )
    return start, end, step, interval


def damping(control: Mapping[str, Value]) -> float:
    """``DAMPT`` of the deck, 1.0 when it sets none; one ESATAN does not take is refused."""
    dampt = float(control.get("DAMPT", 1.0))
    if not 0.0 < dampt <= 2.0:
        raise OpsUnsupportedError(
            "SLCRNC with DAMPT outside (0, 2]", f"DAMPT = {dampt} is not run here"
        )
    return dampt


class OpsRun:
    """The operations blocks of one model and the order ESATAN runs them in.

    ``blocks`` maps ``"$INITIAL"``, ``"$EXECUTION"``, ``"$VARIABLES1"``,
    ``"$VARIABLES2"`` and ``"$OUTPUTS"`` to parsed blocks (any may be left
    out), or to one of each model that has it, in the order they run: ESATAN
    makes a subroutine of each.  ``submodels`` names every submodel in that
    order, for the expressions of the data blocks of one that has no
    ``$VARIABLES1``; ``defines_heaters`` tells that a block may define a heater
    during a solution.  ``trace``, when a list is given, receives one
    ``(block, STEPCT, LOOPCT)`` per block run.  ``stefan`` sets the solver's
    Stefan-Boltzmann constant; by default it is the model's
    ``stefan_boltzmann`` when the core has one.  ``iteration`` chooses how a
    transient step is iterated: ``"esatan"`` (the default) uses ESATAN's
    point iteration when the core's Crank-Nicolson offers it, and otherwise
    the direct solve; ``"direct"`` always the direct solve.  With the direct
    solve, ``forward_step`` starts the iterations from ESATAN's forward step.
    ``output`` is where the blocks' reports and files go (:mod:`.output`);
    ``argument_mismatch`` and ``skip`` are the interpreter's
    (:class:`~.interpreter.Interpreter`).  ``on_outputs`` is called at every
    output time, before ``$OUTPUTS`` and also when ``OUTIME`` leaves that
    block out.  A solution that ends without converging gives the warning
    ``OPS_NOT_CONVERGED``.
    """

    def __init__(
        self,
        model: Any,
        view: ThermalModelView,
        blocks: Mapping[str, ir.Block | Sequence[ir.Block]],
        *,
        library: Library | None = None,
        diagnostics: DiagnosticCollector | None = None,
        genmor: Callable[[], None] | None = None,
        formulas: DataBlockFormulas | None = None,
        defines_heaters: bool = False,
        submodels: Sequence[str] = (),
        stefan: Callable[[float], None] | None = None,
        trace: list[tuple[str, int, int]] | None = None,
        forward_step: bool = True,
        iteration: str = "esatan",
        output: Output | None = None,
        argument_mismatch: Literal["refuse", "convert"] = "refuse",
        skip: Collection[str] | None = None,
        on_outputs: Callable[[], None] | None = None,
    ) -> None:
        if iteration not in _ITERATIONS:
            msg = f"iteration must be one of {sorted(_ITERATIONS)}, not {iteration!r}"
            raise ValueError(msg)
        self.iteration = iteration
        self.model = model
        self.view = view
        self.blocks = {
            name: (given,) if isinstance(given, ir.Block) else tuple(given)
            for name, given in blocks.items()
        }
        self.formulas = (
            formulas if formulas is not None else DataBlockFormulas(view, evaluate=genmor)
        )
        # ESATAN calls the $VARIABLES1 of every model, and one without statements of
        # the user has those of its data blocks.
        solving = self.blocks.get("$VARIABLES1", ())
        self.blocks["$VARIABLES1"] = tuple(
            block
            for submodel in dict.fromkeys((*submodels, *(block.submodel for block in solving), ""))
            for block in [block for block in solving if block.submodel == submodel]
            or [ir.Block("$VARIABLES1", (), submodel=submodel)]
        )
        self._places_formulas = {
            id(block): any(isinstance(stmt, ir.Genmor) for stmt in block.statements())
            for block in self.blocks["$VARIABLES1"]
        }
        self.formulas.placed_by_blocks(
            block.submodel
            for block in self.blocks["$VARIABLES1"]
            if self._places_formulas[id(block)]
        )
        self.defines_heaters = defines_heaters
        self._running = ""  # The submodel of the block that runs, for its GENMOR.
        self.stefan = stefan if stefan is not None else _stefan_setter(model)
        self.trace = trace
        self.forward_step = forward_step
        self.on_outputs = on_outputs
        self._unconverged = 0
        self._progress: _Progress | None = None
        self._forward = ForwardStep()
        self._point_iteration = False
        self._heaters = view.heater_states
        self._follows = False
        self._dampt_noted: set[float] = set()
        library = library if library is not None else default_library()
        library.register(Routine("SOLVFM", (), self._solvfm, doc="Steady state"), replace=True)
        library.register(Routine("SLCRNC", (), self._slcrnc, doc="Crank-Nicolson"), replace=True)
        for name in TRANSIENT_SOLVERS_REFUSED:
            library.register(Routine(name, (), _not_yet(name)), replace=True)
        self.interpreter = Interpreter(
            view,
            library=library,
            diagnostics=diagnostics,
            genmor=self._genmor,
            argument_mismatch=argument_mismatch,
            output=output,
            skip=skip,
        )

    def run(self) -> None:
        """``$INITIAL``, then ``$EXECUTION``."""
        for name, start in _COUNTERS.items():
            self.view.control.setdefault(name, start)
        self._block("$INITIAL")
        self._block("$EXECUTION")

    # -- the schedule ----------------------------------------------------------

    def _block(self, name: str, *, entities_first: bool = False) -> None:
        if self.trace is not None:
            self.trace.append((name, self._integer("STEPCT"), self._integer("LOOPCT")))
        solving = name == "$VARIABLES1"
        if solving:
            self.formulas.begin(entities_first=entities_first)
        for block in self.blocks.get(name, ()):
            self._set("OPBLOK", name.lstrip("$")[:10])
            self._running = block.submodel
            self.interpreter.run(block)
            if solving and not self._places_formulas[id(block)]:
                self.formulas.statements_of(block.submodel)
        if solving:
            self.formulas.end()
        read_arrays_again(self.view)

    def _genmor(self) -> None:
        """GENMOR in a block: the statements of its model's data blocks, here."""
        self.formulas.statements_now(self._running)

    def _solvfm(self, context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
        del context, args
        self._check_stefan("SOLVFM")
        solver = _steady_solver(self.model)
        self._iteration_settings(solver)
        self._set("SOLVER", "SSTH")
        self._set("MODULE", "SOLVFM")
        self._set("LOOPCT", 0)
        self._time_now()
        self._heaters.unmeasured = self.formulas.start(steady=True)
        self._heaters_now(steady=True, start=True)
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
            if self._heaters.waiting:
                raise _late_table(done)

        callbacks.solver_loop = iteration
        callbacks.active = True
        self._heaters.locked = True
        try:
            with self.formulas.alone():
                solver.initialize()
                solver.solve()
            if not getattr(solver, "converged", True):
                self._not_converged("SOLVFM", f"after {done} iterations")
            solver.deinitialize()
        finally:
            # The registry takes no None: an empty callable stands for "none".
            callbacks.solver_loop = previous[0] if previous[0] is not None else _nothing
            callbacks.active = previous[1]
            self._heaters.locked = False
        self._set("LOOPCT", done)
        self._heaters_now(steady=True, start=False)
        self._heaters.after_steady()
        self._block("$VARIABLES1")
        self._set("STEPCT", self._integer("STEPCT") + 1)
        self._block("$VARIABLES2")
        self._outputs()
        self._set("SOLVER", " ")

    def _time_now(self) -> None:
        """Give the model ``TIMEM``, for what is evaluated outside the solver."""
        tmm = self.view.tmm
        tmm.time = float(self.view.control.get("TIMEM", tmm.time))

    def _heaters_now(self, *, steady: bool, start: bool) -> None:
        """Evaluate the model's native heaters before a ``$VARIABLES1`` run outside the solver.

        ESATAN updates its heaters at the top of every ``$VARIABLES1``; the
        solver does it in the calls it makes, this the ones the run makes
        itself: before a solution (``start``) and after a steady one, at
        ``TIMEM``.
        """
        if start:
            self._heaters.waiting = False
        read_arrays_again(self.view, solving=True)
        if not len(self._heaters):
            return
        self._time_now()
        if start:
            self._heaters.begin(steady=steady)
        self._heaters.update()

    def _iteration_settings(self, solver: Any) -> None:
        """``NLOOP`` and ``RELXCA`` of the deck, when it sets them."""
        control = self.view.control
        if control.get("NLOOP") is not None:
            solver.max_iterations = int(control["NLOOP"])
        if control.get("RELXCA") is not None:
            solver.tolerance = float(control["RELXCA"])

    def _damping(self, solver: Any) -> None:
        """``DAMPT`` of the deck: the steps are solved directly, which converges without it."""
        dampt = damping(self.view.control)
        if dampt == 1.0:
            return
        if self._point_iteration:
            self._point_iteration = _choose_iteration(solver, esatan=False)
        if self._follows:
            self.interpreter.diagnostics.warning(
                "OPS_DAMPT_HEATER",
                f"DAMPT = {dampt} with a heater whose power follows a temperature: here it is the "
                "power at the temperatures the step converges to; ESATAN-TMS leaves it at that of "
                "the second damped iteration, which this solver does not make",
            )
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
        grid = self._grid()
        self._check_stefan("SLCRNC")
        solver = _transient_solver(self.model)
        self._iteration_settings(solver)
        self._follows = self.defines_heaters or power_follows_temperature(self.view.tmm)
        self._point_iteration = _choose_iteration(
            solver, esatan=self._follows or self.iteration == "esatan"
        )
        if self._point_iteration and self.iteration != "esatan":
            self.interpreter.diagnostics.info(
                "OPS_HEATER_ITERATION",
                "SLCRNC iterates its steps as ESATAN-TMS does: the power of a heater of the model "
                "follows a temperature, and is that of the second iteration"
                if power_follows_temperature(self.view.tmm)
                else "SLCRNC iterates its steps as ESATAN-TMS does: the blocks it runs define "
                "heaters",
            )
        self._damping(solver)
        _schedule_formulas(
            solver, every_iteration=grid.every_iteration or not self._point_iteration
        )
        self._set("SOLVER", "TRTH")
        self._set("MODULE", "SLCRNC")
        start, first_end = grid.times(0)
        self._set("DTIMEU", first_end - start)
        # The first call: $VARIABLES1 with TIMEN a step on, then the outputs at the start.
        self._set("TIMEO", start)
        self._set("TIMEN", first_end)
        self._set("TIMEM", start)
        self._time_now()
        self._heaters.unmeasured = self.formulas.start()
        self._heaters_now(steady=False, start=True)
        self._block("$VARIABLES1")
        self._set("TIMEN", start)
        self._outputs()
        first, forward_done = 0, False
        self._unconverged = 0
        while True:
            try:
                self._solve_from(solver, grid, first, forward_done)
                break
            except _Restart as restart:  # a node status or a heater's table changed
                first, forward_done = restart.step, restart.forward_done
                self.formulas.follow_statuses()
                self._define_waiting_heaters()
            except OpsUnsupportedError as error:
                # The solver's own refusal; one of a statement has its line.
                error.partial = not error.line
                raise
        if self._unconverged:
            steps = f"in {self._unconverged} of its {grid.steps} time steps"
            self._not_converged("SLCRNC", steps)
        self._set("TIMEO", grid.end)  # Until now, the start of the last step.
        self._set("SOLVER", " ")

    def _define_waiting_heaters(self) -> None:
        """Those that waited for a solver to end; the PID ones cannot start again."""
        if _has_pid_heaters(self.model):
            raise OpsUnsupportedError(
                "network changed between time steps with PID heaters",
                "the solver starts again after the change, and with it the PID terms; ESATAN's "
                "SLCRNC keeps them",
            )
        self._heaters.waiting = False
        read_arrays_again(self.view, solving=True)

    def _changed(self, progress: _Progress) -> bool:
        """Whether the blocks changed what the solver at work cannot take as it runs."""
        return self._heaters.waiting or _structure(self.model) != progress.structure

    def _not_converged(self, routine: str, where: str) -> None:
        control = self.view.control
        limits = [f"{n} = {control[n]}" for n in ("NLOOP", "RELXCA") if control.get(n) is not None]
        self.interpreter.diagnostics.warning(
            "OPS_NOT_CONVERGED",
            f"{routine} had not converged {where} ({', '.join(limits) or 'no limits set'}); "
            "the run goes on from the temperatures reached",
        )

    def _grid(self) -> _Grid:
        """SLCRNC's steps from TIMEO to TIMEND, as ESATAN-TMS takes them."""
        control = self.view.control
        for name, value in control.items():
            refused = refused_control(name, value)
            if refused is not None:
                raise refused
        return _Grid.esatan(*time_step(control), self._integer("METHOD") == 2)

    def _solve_from(self, solver: Any, grid: _Grid, first: int, forward_done: bool) -> None:
        """Solve steps ``first`` .. the last, a run of the solver per piece of the grid.

        In each run pycanha calls ``solver_loop`` once at the start, once
        before each step (at the start temperatures: the forward step) and
        before each iteration of the step's end, which ``time_change`` opens;
        the blocks run from those callbacks.  A node status changed between
        steps restarts the solver there (``_Restart``); one changed during a
        step's iterations is refused.
        """
        pieces = grid.pieces(first)
        if len(pieces) > 1 and _has_pid_heaters(self.model):
            low, high = grid.times(first)[0], grid.end
            raise OpsUnsupportedError(
                "SLCRNC in several runs of the solver with PID heaters",
                f"the steps from {low} to {high} need {len(pieces)} runs of the solver, and each "
                "starts the PID terms again; ESATAN's SLCRNC keeps them",
            )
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
            with self.formulas.alone(), self._heaters.alone():
                for low, high in pieces:
                    _solve_piece(solver, progress, low, high)
        except _Restart:
            raise
        except Exception:
            if not progress.moved:
                raise
            # The core stops a step whose network changed under it.
        finally:
            self._unconverged += progress.unconverged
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

    def _current(self) -> _Progress:
        if self._progress is None:  # pragma: no cover - the callbacks are set with it
            raise OpsRuntimeError("no transient run in progress", code="OPS_SOLVER")
        return self._progress

    def _on_loop(self, _context: object) -> None:
        progress = self._current()
        if progress.phase == "start":
            progress.phase = "between"
            if not progress.skip:
                self._heaters.update()  # The solver has started its PID terms.
        elif progress.phase == "between":
            progress.phase = "forward"
            if progress.skip:  # run before the restart
                progress.skip = False
                return
            old, new = progress.grid.times(progress.step)
            for name, value in (
                ("TIMEO", old),
                ("TIMEN", new),
                ("TIMEM", old),
                ("DTIMEU", new - old),
            ):
                self._set(name, value)
            self._set("LOOPCT", 0)
            self._heaters.update()
            # The forward step, at the start temperatures.
            self._block("$VARIABLES1", entities_first=True)
            if self._changed(progress):
                raise _Restart(progress.step, forward_done=True)
        elif progress.phase == "backward":
            progress.iterations += 1
            self._set("LOOPCT", progress.iterations)
            # The core's point iteration takes the forward step itself.
            if progress.iterations == 1 and self.forward_step and not self._point_iteration:
                self._forward.apply(self.model, self.view, progress.grid.step)
            if progress.grid.every_iteration or progress.iterations <= 2:
                self._heaters.update()
                self._block("$VARIABLES1", entities_first=self._point_iteration)
                if self._heaters.waiting:
                    raise _late_table(progress.iterations)
                progress.moved = progress.moved or self._changed(progress)
            elif not self._point_iteration:
                if self._follows:  # With DAMPT, the power is the converged step's.
                    self._heaters.update()
                self.formulas.refresh()

    def _on_time_change(self, context: Any) -> None:
        progress = self._current()
        old, new = progress.grid.times(progress.step)
        if progress.phase == "forward" and float(context.time) > old:
            progress.phase = "backward"
            progress.iterations = 0
            self._set("TIMEM", new)

    def _on_step_end(self, context: object) -> None:
        progress = self._current()
        step = progress.step
        start, end = progress.grid.times(step)
        reached = getattr(context, "time", None)
        if reached is not None and abs(float(reached) - end) > _STEP_TOLERANCE * progress.grid.step:
            raise OpsUnsupportedError(
                "transient solver with other time steps",
                f"the solver's step {step + 1} ended at {float(reached)!r}, ESATAN's at {end!r}",
            )
        if not self._point_iteration and not progress.grid.every_iteration:
            self.formulas.refresh()
        self._heaters.end_step(end - start)
        self._set("LOOPCT", progress.iterations)
        self._set("STEPCT", self._integer("STEPCT") + 1)
        self._block("$VARIABLES2")
        if progress.grid.output_after(step):
            self._outputs()
        progress.step, progress.phase = step + 1, "between"
        if self._changed(progress) and step + 1 < progress.grid.steps:
            raise _Restart(step + 1, forward_done=False)

    def _outputs(self) -> None:
        if self.on_outputs is not None:
            self.on_outputs()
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
    """SLCRNC's time steps: step ``k`` runs from ``times(k)[0]`` to ``ends[k]``.

    ``step`` is ``DTIMEI``; ``outputs`` are the steps ``$OUTPUTS`` follows.
    """

    start: float
    step: float
    ends: tuple[float, ...]
    outputs: frozenset[int]
    every_iteration: bool

    @classmethod
    def esatan(
        cls, start: float, end: float, step: float, interval: float, every_iteration: bool
    ) -> _Grid:
        """The steps ESATAN-TMS takes: each output time and the end close a ``_steps`` stretch."""
        closes = []
        k = 1
        while start + k * interval < end - _STEP_TOLERANCE * step:
            closes.append(start + k * interval)
            k += 1
        closes.append(end)
        ends: list[float] = []
        outputs = set()
        low = start
        for high in closes:
            ends.extend(_steps(low, high, step))
            outputs.add(len(ends) - 1)
            low = high
        return cls(start, step, tuple(ends), frozenset(outputs), every_iteration)

    @property
    def steps(self) -> int:
        return len(self.ends)

    @property
    def end(self) -> float:
        return self.ends[-1]

    def times(self, k: int) -> tuple[float, float]:
        return (self.start if k == 0 else self.ends[k - 1]), self.ends[k]

    def output_after(self, k: int) -> bool:
        return k in self.outputs

    def pieces(self, first: int) -> list[tuple[int, int]]:
        """Steps ``first`` .. the last as ``(low, high)`` runs the solver takes as they are here.

        pycanha's Crank-Nicolson, run from ``a`` to ``b`` in steps of
        ``DTIMEI``, takes ``_steps(a, b, DTIMEI)``: ESATAN's rule without the
        output times. A run of full steps, with the one or two steps that
        end it, is one piece where that gives the same steps; any other
        step is a piece of its own, which the solver takes whole.
        """
        found = []
        low = first
        while low < self.steps:
            a = self.times(low)[0]
            full = low
            while full < self.steps and _close(
                self.ends[full], a + (full - low + 1) * self.step, self.step
            ):
                full += 1
            high = next(
                (
                    h
                    for h in (full + 2, full + 1, full)
                    if low < h <= self.steps and self._taken_as(low, h)
                ),
                low + 1,
            )
            found.append((low, high))
            low = high
        return found

    def _taken_as(self, low: int, high: int) -> bool:
        """Whether the solver's own rule, from their start to their end, gives these steps."""
        own = _steps(self.times(low)[0], self.ends[high - 1], self.step)
        return len(own) == high - low and all(
            _close(a, b, self.step) for a, b in zip(own, self.ends[low:high], strict=True)
        )


def _steps(low: float, high: float, step: float) -> list[float]:
    """The step ends from ``low`` to ``high``: ``step`` while two remain, then one or two equal."""
    ends = []
    n = 0
    while high - (low + n * step) >= 2.0 * step - _STEP_TOLERANCE * step:
        n += 1
        ends.append(low + n * step)
    t = low + n * step
    rest = high - t
    if rest > step + _STEP_TOLERANCE * step:
        ends.append(t + rest / 2.0)
    ends.append(high)
    return ends


def _close(a: float, b: float, step: float) -> bool:
    return abs(a - b) <= _STEP_TOLERANCE * step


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
    unconverged: int = 0


class _Restart(Exception):  # noqa: N818 - control flow, not an error
    """The network's structure changed between steps: solve again from ``step``."""

    def __init__(self, step: int, *, forward_done: bool) -> None:
        super().__init__(step)
        self.step = step
        self.forward_done = forward_done


def _solve_piece(solver: Any, progress: _Progress, low: int, high: int) -> None:
    """One run of the solver over steps ``low`` .. ``high - 1``, taken as the grid has them."""
    grid = progress.grid
    start, end = grid.times(low)[0], grid.times(high - 1)[1]
    progress.phase = "start"
    solver.set_simulation_time(start, end, grid.step, end - start)
    try:
        solver.initialize()
        solver.solve()
    finally:
        if hasattr(solver, "report"):  # An older core keeps no count.
            progress.unconverged += solver.report().nonconverged_steps
        solver.deinitialize()
    if progress.step != high:  # pragma: no cover - every core so far calls back
        msg = "the transient solver did not report every step"
        raise OpsRuntimeError(msg, code="OPS_SOLVER")


def _late_table(iteration: int) -> OpsUnsupportedError:
    """The refusal of a heater whose table the solver would need between two iterations."""
    return OpsUnsupportedError(
        "heater defined with another load array during the iterations of a solution",
        "HEATER_DEFINE in $VARIABLES1 gives a heater a load array for the first time, or one of "
        f"another kind or length, with LOOPCT = {iteration}; it can with LOOPCT = 0, or in "
        "another block",
    )


def _has_pid_heaters(model: Any) -> bool:
    """Whether the model holds PID heaters, whose terms each run of the solver starts again."""
    heaters = getattr(getattr(model, "tmm", model), "heaters", None)
    if heaters is None or not hasattr(heaters, "pid"):
        return False
    return any(heaters.pid(name) is not None for name in heaters.names)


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
    The direct solve needs few iterations and each goes far, so after two of
    them the data would stay those of temperatures not yet converged: it
    refreshes them before every one.  The core's ``formula_iterations`` is the
    number of iterations before which the formulas run, and with them the
    model's heaters; 0 for all of them.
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


def refused_solver(name: str) -> OpsUnsupportedError:
    """The refusal of one of :data:`TRANSIENT_SOLVERS_REFUSED`."""
    return OpsUnsupportedError(
        name,
        f"{name}: this transient solution is not run by pycanha yet (SLCRNC is)",
        code="OPS_UNSUPPORTED_ROUTINE",
    )


def _not_yet(name: str) -> Callable[[CallContext, Sequence[Ref | FArray | CName]], None]:
    def run(context: CallContext, args: Sequence[Ref | FArray | CName]) -> None:
        del context, args
        raise refused_solver(name)

    return run
