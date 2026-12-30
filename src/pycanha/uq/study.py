"""Uncertainty studies of a thermal model: steady state and transient.

A study ties a model, its uncertain parameters and its key model outputs (the
temperatures of some diffusive nodes) together, and runs on them:

* :meth:`~SteadyStudy.sensitivity` - the specific uncertainties, the change of
  every output with each item at the ends of its range;
* :meth:`~SteadyStudy.classical` - the classical analysis of
  ECSS-E-HB-31-03A section 6.3, equation 6-1 on those changes;
* :meth:`~SteadyStudy.monte_carlo` - the stochastic analysis of section 6.4;
* :meth:`~SteadyStudy.linearity` - the first-order route against direct solves.

The first-order route uses the derivatives pycanha-core computes:
``SteadyState.jacobian()`` for a steady state, the ``JacobianPropagation``
transient for a transient. A parameter the core gives no derivative for (one
no parameter formula reads, or read by a formula that also reads entities) is
derived by central differences of the solved model instead, and so are all of
them in a model with a formula or a callback written in Python: the core cannot
tell which parameters that code reads. ``derivative_sources`` of a result says
which route each parameter took.

Every solve of an analysis starts from the same state, and every analysis
leaves the model as it found it: parameter values, node temperatures and loads,
couplings, model time, what the heaters remember and the parameters selected
for derivatives are restored, and the solvers it creates are its own (the
model's own solvers keep their settings). What a callback keeps outside the
model, in a variable of its own, it has to reset itself.
"""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pycanha.parameters import CallableFormula
from pycanha.tmm import keys as node_keys

from .parameters import Range, UncertainParameter, items_of
from .results import Classical, Kmo, Linearity, MonteCarlo, Sensitivity, SurrogateCheck

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from numpy.typing import NDArray

    from ..thermalmodel import ThermalModel

__all__ = ["SteadyStudy", "TransientStudy"]

Derivatives = Literal["auto", "core", "finite-difference"]

_CALLBACKS = ("solver_loop", "time_change", "after_timestep")
_STUDY_COUNTER = itertools.count()


def _check_route(derivatives: str, fd_step: float) -> None:
    if derivatives not in ("auto", "core", "finite-difference"):
        msg = f"derivatives must be 'auto', 'core' or 'finite-difference', not {derivatives!r}"
        raise ValueError(msg)
    if not fd_step > 0.0:
        msg = "fd_step must be > 0"
        raise ValueError(msg)


def _node_attribute_t() -> Any:
    import pycanha_core as pcc  # noqa: PLC0415 - the extension is loaded with the model

    return pcc.tmm.NodeAttribute.T


class _Linear:
    """First-order response of the outputs to parameter changes."""

    def __init__(
        self,
        evaluate: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        nominal: NDArray[np.float64],
        sources: dict[str, str],
    ) -> None:
        self.evaluate = evaluate
        self.nominal = nominal
        self.sources = sources


class _Study(ABC):
    """What the steady and the transient study share."""

    def __init__(
        self,
        model: ThermalModel,
        parameters: Sequence[UncertainParameter],
        outputs: Sequence[int | str] | None,
        settings: Any,
    ) -> None:
        self._model = model
        self._parameters = tuple(parameters)
        if not self._parameters:
            msg = "a study needs at least one uncertain parameter"
            raise ValueError(msg)
        self._items = items_of(self._parameters)
        store = model.parameters
        missing = [p.name for p in self._parameters if not store.contains(p.name)]
        if missing:
            msg = f"parameters not in the model: {missing}"
            raise ValueError(msg)
        self._settings = settings
        # By key (pycanha.tmm.keys): two nodes of different submodels may share a number.
        self._outputs = self._resolve_outputs(outputs)
        self._output_names = tuple(self._node_name(k) for k in self._outputs)
        self._tag = f"uq_study_{next(_STUDY_COUNTER)}"
        # The model's state when the running analysis started.
        self._found: Any = None

    # -- what a study is made of -------------------------------------------------

    @property
    def parameters(self) -> tuple[UncertainParameter, ...]:
        return self._parameters

    @property
    def items(self) -> tuple[str, ...]:
        """The items of the sensitivity analysis: groups and the parameters outside any group."""
        return tuple(item.name for item in self._items)

    @property
    def outputs(self) -> tuple[int | str, ...]:
        """The diffusive nodes whose temperatures are the key model outputs.

        A node by its number, or as ``"panel:12"`` when it is of a submodel.
        """
        return self._output_names

    @property
    @abstractmethod
    def kmos(self) -> tuple[Kmo, ...]:
        """The key model outputs, in the order of every result's columns."""

    def _node_name(self, node_key: int) -> int | str:
        if node_keys.submodel(node_key) == node_keys.ROOT:
            return node_key
        return node_keys.label(self._model, node_key)

    def _resolve_outputs(self, outputs: Sequence[int | str] | None) -> tuple[int, ...]:
        diffusive = node_keys.diffusive(self._model)
        if outputs is None:
            if not diffusive:
                msg = "the model has no diffusive node"
                raise ValueError(msg)
            return tuple(diffusive)
        known = set(diffusive)
        chosen: list[int] = []
        for n in outputs:
            k = node_keys.parse(self._model, n) if isinstance(n, str) else int(n)
            if k is None or (k not in known and not node_keys.is_node(self._model, k)):
                msg = f"node {n} is not in the model"
                raise ValueError(msg)
            if k not in known:
                msg = f"node {n} is a boundary node: its temperature is an input, not an output"
                raise ValueError(msg)
            chosen.append(k)
        if len(set(chosen)) != len(chosen):
            msg = "an output node is given more than once"
            raise ValueError(msg)
        return tuple(chosen)

    # -- the model's state -------------------------------------------------------

    def _nominal_values(self) -> NDArray[np.float64]:
        store = self._model.parameters
        out = np.empty(len(self._parameters))
        for i, p in enumerate(self._parameters):
            value = store.get_parameter(p.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                msg = f"parameter {p.name!r} is not a real number ({type(value).__name__})"
                raise TypeError(msg)
            out[i] = float(value)
        return out

    def _ranges(self, nominal: NDArray[np.float64]) -> tuple[Range, ...]:
        return tuple(p.at(float(v)) for p, v in zip(self._parameters, nominal, strict=True))

    def _apply(self, values: NDArray[np.float64]) -> None:
        store = self._model.parameters
        for p, v in zip(self._parameters, values, strict=True):
            store.set_parameter(p.name, float(v))
        self._model.tmm.formulas.apply_formulas()

    def _state(self) -> Any:
        """A copy of everything a solve changes in the model."""
        from ..tmm import ModelState  # noqa: PLC0415

        return ModelState(self._model.tmm)

    def _start_from(self, state: Any, values: NDArray[np.float64]) -> None:
        # Not from where the last run ended: a thermostat keeps its switch, and a
        # callback leaves its loads, until the next evaluation changes them.
        state.restore(self._model.tmm)
        self._apply(values)

    def _registry(self) -> Any:
        return self._model.tmm.formulas.parameters_with_derivatives

    def _select_derivatives(self, names: Sequence[str]) -> None:
        reg = self._registry()
        for name in list(reg.parameter_names):
            reg.remove_parameter(name)
        for name in names:
            reg.add_parameter(name)

    @contextmanager
    def _session(self) -> Iterator[NDArray[np.float64]]:
        """Run an analysis and put the model back as it was."""
        nominal = self._nominal_values()
        self._found = self._state()
        selected = list(self._registry().parameter_names)
        try:
            yield nominal
        finally:
            self._apply(nominal)
            self._found.restore(self._model.tmm)
            self._found = None
            self._select_derivatives(selected)

    # -- one evaluation of the outputs -------------------------------------------

    @abstractmethod
    def _open(self, nominal: NDArray[np.float64]) -> None:
        """Create the solvers and solve the nominal case."""

    @abstractmethod
    def _close(self) -> None:
        """Release what _open made."""

    @abstractmethod
    def _nominal_outputs(self) -> NDArray[np.float64]:
        """The outputs of the nominal case solved by _open."""

    @abstractmethod
    def _direct(self, values: NDArray[np.float64]) -> NDArray[np.float64] | None:
        """The outputs with the parameters at ``values``, or None if the solve failed."""

    @abstractmethod
    def _linear(
        self,
        nominal: NDArray[np.float64],
        ranges: tuple[Range, ...],
        derivatives: Derivatives,
        fd_step: float,
    ) -> _Linear:
        """The first-order response at the nominal case."""

    @contextmanager
    def _opened(self, nominal: NDArray[np.float64]) -> Iterator[None]:
        self._open(nominal)
        try:
            yield
        finally:
            self._close()

    # -- the analyses ------------------------------------------------------------

    def _end_values(
        self, nominal: NDArray[np.float64], ranges: tuple[Range, ...]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[NDArray[np.float64]]]:
        """Parameter values at the low and high ends, and the 2 x items value sets."""
        low = np.array([r.ends()[0] for r in ranges])
        high = np.array([r.ends()[1] for r in ranges])
        sets: list[NDArray[np.float64]] = []
        for item in self._items:
            for ends in (high, low):
                values = nominal.copy()
                idx = list(item.members)
                values[idx] = ends[idx]
                sets.append(values)
        return low, high, sets

    def _sensitivity(
        self,
        nominal: NDArray[np.float64],
        ranges: tuple[Range, ...],
        method: str,
        derivatives: Derivatives,
        fd_step: float,
    ) -> Sensitivity:
        low, high, sets = self._end_values(nominal, ranges)
        sources: dict[str, str] = {}
        if method == "derivative":
            linear = self._linear(nominal, ranges, derivatives, fd_step)
            base = linear.nominal
            out = linear.evaluate(np.vstack(sets) - nominal)
            sources = linear.sources
        elif method == "direct":
            base = self._nominal_outputs()
            rows = []
            for values in sets:
                res = self._direct(values)
                if res is None:
                    msg = f"the model did not solve with {dict(self._named(values))}"
                    raise RuntimeError(msg)
                rows.append(res)
            out = np.vstack(rows)
        else:
            msg = f"method must be 'derivative' or 'direct', not {method!r}"
            raise ValueError(msg)
        change = out - base
        return Sensitivity(
            kmos=self.kmos,
            items=self.items,
            natures=tuple(item.nature for item in self._items),
            parameters=tuple(p.name for p in self._parameters),
            nominal=base,
            plus=change[0::2],
            minus=change[1::2],
            method=method,
            minus_values=low,
            plus_values=high,
            derivative_sources=sources,
        )

    def _named(self, values: NDArray[np.float64]) -> list[tuple[str, float]]:
        return [(p.name, float(v)) for p, v in zip(self._parameters, values, strict=True)]

    def sensitivity(
        self,
        method: str = "derivative",
        *,
        derivatives: Derivatives = "auto",
        fd_step: float = 0.01,
    ) -> Sensitivity:
        """The change of every output with each item at the two ends of its range.

        ``method="derivative"`` (the default) takes the first-order change from
        the derivatives of the outputs: one solve, plus pycanha-core's
        derivatives, for every parameter at once. ``method="direct"`` solves the
        model again with each item at each end: two solves per item, exact for
        any model, as the classical analysis of the handbook is written.

        ``derivatives`` chooses where the derivatives come from: ``"auto"`` (the
        core where it gives them whole, central differences of the solved model
        for the rest), ``"core"`` (the core alone: an error if it cannot) or
        ``"finite-difference"``. ``fd_step`` is the step of the central
        differences as a fraction of the half-width of each range.
        """
        if method not in ("derivative", "direct"):
            msg = f"method must be 'derivative' or 'direct', not {method!r}"
            raise ValueError(msg)
        _check_route(derivatives, fd_step)
        with self._session() as nominal, self._opened(nominal):
            return self._sensitivity(nominal, self._ranges(nominal), method, derivatives, fd_step)

    def classical(
        self,
        method: str = "derivative",
        *,
        derivatives: Derivatives = "auto",
        fd_step: float = 0.01,
    ) -> Classical:
        """Classical uncertainty analysis, ECSS-E-HB-31-03A section 6.3 (equation 6-1).

        The sensitivity analysis of :meth:`sensitivity` (same arguments), then
        its changes combined per output: statistical items in quadrature,
        systematic ones added.
        """
        return Classical.from_sensitivity(
            self.sensitivity(method, derivatives=derivatives, fd_step=fd_step)
        )

    def linearity(self, *, derivatives: Derivatives = "auto", fd_step: float = 0.01) -> Linearity:
        """The first-order changes against direct solves at the ends of every range."""
        _check_route(derivatives, fd_step)
        with self._session() as nominal, self._opened(nominal):
            ranges = self._ranges(nominal)
            first = self._sensitivity(nominal, ranges, "derivative", derivatives, fd_step)
            direct = self._sensitivity(nominal, ranges, "direct", derivatives, fd_step)
        return Linearity(derivative=first, direct=direct)

    def _draws(
        self, ranges: tuple[Range, ...], samples: int, sampling: str, seed: int | None
    ) -> NDArray[np.float64]:
        rng = np.random.default_rng(seed)
        d = len(self._items)
        if sampling == "lhs":
            from scipy.stats import qmc  # noqa: PLC0415 - scipy.stats is slow to import

            u = np.asarray(qmc.LatinHypercube(d=d, rng=rng).random(samples), dtype=np.float64)
        elif sampling == "random":
            u = rng.random((samples, d))
        else:
            msg = f"sampling must be 'lhs' or 'random', not {sampling!r}"
            raise ValueError(msg)
        values = np.empty((samples, len(ranges)))
        for col, item in enumerate(self._items):
            for i in item.members:
                values[:, i] = ranges[i].draw(u[:, col])
        return values

    def monte_carlo(
        self,
        samples: int = 1000,
        *,
        evaluator: str = "linear",
        sampling: str = "lhs",
        seed: int | None = None,
        check: int = 0,
        derivatives: Derivatives = "auto",
        fd_step: float = 0.01,
    ) -> MonteCarlo:
        """Stochastic uncertainty analysis, ECSS-E-HB-31-03A section 6.4.

        ``samples`` draws of every item from its law (Latin hypercube by
        default, ``sampling="random"`` for plain random draws), the members of
        a group from one draw. ``evaluator="linear"`` (the default) takes the
        outputs of each draw from the first-order response (one solve and the
        derivatives, so any number of draws is cheap); ``"direct"`` solves the
        model for every draw, which holds for any model (thermostats, strong
        radiation) at one solve per draw.

        ``check`` draws of a linear analysis are also solved directly and kept
        in :attr:`MonteCarlo.check`: the error of the linear response measured
        where the uncertainty is read, not only at the ends of each range.
        """
        _check_route(derivatives, fd_step)
        if samples < 2:
            msg = "a Monte Carlo analysis needs at least 2 samples"
            raise ValueError(msg)
        if evaluator not in ("linear", "direct"):
            msg = f"evaluator must be 'linear' or 'direct', not {evaluator!r}"
            raise ValueError(msg)
        with self._session() as nominal, self._opened(nominal):
            ranges = self._ranges(nominal)
            values = self._draws(ranges, samples, sampling, seed)
            failed = 0
            sources: dict[str, str] = {}
            checked: SurrogateCheck | None = None
            if evaluator == "linear":
                linear = self._linear(nominal, ranges, derivatives, fd_step)
                base = linear.nominal
                out = linear.evaluate(values - nominal)
                sources = linear.sources
                if check > 0:
                    picks = np.arange(min(check, samples), dtype=np.int64)
                    direct = np.vstack([self._direct_or_nan(values[i]) for i in picks])
                    checked = SurrogateCheck(picks, out[picks], direct)
            else:
                base = self._nominal_outputs()
                out = np.vstack([self._direct_or_nan(row) for row in values])
                failed = int(np.sum(~np.all(np.isfinite(out), axis=1)))
        return MonteCarlo(
            kmos=self.kmos,
            nominal=base,
            samples=out,
            parameters=tuple(p.name for p in self._parameters),
            values=values,
            evaluator=evaluator,
            sampling=sampling,
            seed=seed,
            failed=failed,
            check=checked,
            derivative_sources=sources,
        )

    def _direct_or_nan(self, values: NDArray[np.float64]) -> NDArray[np.float64]:
        res = self._direct(values)
        if res is None:
            return np.full(len(self.kmos), math.nan)
        return res

    # -- derivatives -------------------------------------------------------------

    def _fd_steps(self, ranges: tuple[Range, ...], fd_step: float) -> NDArray[np.float64]:
        if not fd_step > 0.0:
            msg = "fd_step must be > 0"
            raise ValueError(msg)
        return np.array([fd_step * r.half_width() for r in ranges])

    def _core_derives(self, derivatives: Derivatives) -> bool:
        """Whether the core can be asked for derivatives, which are whole when it gives them.

        To the core, what Python code writes is a constant. That code may read
        any parameter, and the core's derivative would leave that part out.
        """
        if derivatives == "finite-difference":
            return False
        callbacks = self._model.callbacks
        code = next(
            (
                f"the formula of {formula.entity.string_representation()}"
                for formula in self._model.tmm.formulas
                if isinstance(formula, CallableFormula)
            ),
            "",
        )
        if not code and callbacks.active:
            code = next((f"the callback {c}" for c in _CALLBACKS if getattr(callbacks, c)), "")
        if code and derivatives == "core":
            msg = (
                f"{code} is written in Python, and pycanha-core gives no derivative of what it "
                "does with the parameters: use derivatives='auto' or 'finite-difference'"
            )
            raise RuntimeError(msg)
        return not code

    def _accepted(self, names: Sequence[str], probe: Callable[[Sequence[str]], bool]) -> list[str]:
        """The parameters the core derives, from ``probe`` (True when it accepts a set)."""
        if not names:
            return []
        if probe(names):
            return list(names)
        return [name for name in names if probe([name])]

    def _diffusive_rows(self) -> list[int]:
        """Rows of the outputs in the core's derivative matrices (diffusive nodes, model order)."""
        order = {k: i for i, k in enumerate(node_keys.diffusive(self._model))}
        return [order[n] for n in self._outputs]


class SteadyStudy(_Study):
    """Uncertainty of a steady state.

    ``outputs`` are the diffusive nodes whose temperatures are the key model
    outputs (all of them by default): node numbers, or ``"panel:12"`` for node
    12 of submodel ``panel``. ``settings`` (a
    :class:`pycanha.solvers.Settings`) are applied to the steady-state solver
    the study creates; by default it has the solver's defaults. Each draw
    starts from the nominal solution.
    """

    def __init__(
        self,
        model: ThermalModel,
        parameters: Sequence[UncertainParameter],
        outputs: Sequence[int | str] | None = None,
        *,
        settings: Any = None,
    ) -> None:
        super().__init__(model, parameters, outputs, settings)
        self._solver: Any = None
        self._solution: Any = None
        self._base: NDArray[np.float64] | None = None

    @property
    def kmos(self) -> tuple[Kmo, ...]:
        return tuple(Kmo("T", n) for n in self._output_names)

    def _read(self) -> NDArray[np.float64]:
        return node_keys.get_values(self._model, _node_attribute_t(), self._outputs)

    def _open(self, nominal: NDArray[np.float64]) -> None:
        from ..solvers.steady import SteadyState  # noqa: PLC0415

        solver = SteadyState(self._model.tmm)
        if self._settings is not None:
            solver.set_settings(self._settings)
        solver.initialize()
        self._solver = solver
        self._start_from(self._found, nominal)
        solver.solve()
        if not solver.converged:
            self._close()
            msg = "the nominal steady state did not converge"
            raise RuntimeError(msg)
        self._solution = self._state()
        self._base = self._read()

    def _close(self) -> None:
        if self._solver is not None:
            self._solver.deinitialize()
        self._solver = None
        self._solution = None
        self._base = None

    def _nominal_outputs(self) -> NDArray[np.float64]:
        assert self._base is not None  # noqa: S101 - set by _open
        return self._base.copy()

    def _solve_at(self, values: NDArray[np.float64]) -> bool:
        self._start_from(self._solution, values)
        self._solver.solve()
        return bool(self._solver.converged)

    def _direct(self, values: NDArray[np.float64]) -> NDArray[np.float64] | None:
        return self._read() if self._solve_at(values) else None

    def _linear(
        self,
        nominal: NDArray[np.float64],
        ranges: tuple[Range, ...],
        derivatives: Derivatives,
        fd_step: float,
    ) -> _Linear:
        names = [p.name for p in self._parameters]
        base = self._nominal_outputs()
        jac = np.zeros((len(self._outputs), len(names)))
        sources: dict[str, str] = {}
        core: list[str] = []
        if self._core_derives(derivatives):
            core = self._core_jacobian(nominal, names, derivatives, jac)
            sources.update(dict.fromkeys(core, "core"))
        steps = self._fd_steps(ranges, fd_step)
        for i, name in enumerate(names):
            if name in sources:
                continue
            sources[name] = "finite-difference"
            h = steps[i]
            if h == 0.0:
                continue
            hi = nominal.copy()
            lo = nominal.copy()
            hi[i] += h
            lo[i] -= h
            up = self._direct(hi)
            down = self._direct(lo)
            if up is None or down is None:
                msg = f"the model did not solve around the nominal value of {name!r}"
                raise RuntimeError(msg)
            jac[:, i] = (up - down) / (2.0 * h)
        self._apply(nominal)

        def evaluate(delta: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(base + delta @ jac.T, dtype=np.float64)

        return _Linear(evaluate, base, sources)

    def _core_jacobian(
        self,
        nominal: NDArray[np.float64],
        names: list[str],
        derivatives: Derivatives,
        jac: NDArray[np.float64],
    ) -> list[str]:
        solver = self._solver
        if not hasattr(solver, "jacobian"):
            if derivatives == "core":
                msg = (
                    "this pycanha-core has no SteadyState.jacobian(): "
                    "use derivatives='auto' or 'finite-difference'"
                )
                raise RuntimeError(msg)
            return []
        if not self._solve_at(nominal):
            msg = "the nominal steady state did not converge"
            raise RuntimeError(msg)

        def probe(subset: Sequence[str]) -> bool:
            self._select_derivatives(subset)
            try:
                solver.jacobian()
            except ValueError:
                return False
            except RuntimeError:
                # The model's own derivatives have no solution there: heaters
                # that hold temperatures that depend on each other, say.
                if derivatives == "core":
                    raise
                return False
            return True

        accepted = self._accepted(names, probe)
        if derivatives == "core" and len(accepted) != len(names):
            refused = [n for n in names if n not in accepted]
            msg = f"pycanha-core gives no derivative for {refused}"
            raise RuntimeError(msg)
        if not accepted:
            return []
        self._select_derivatives(accepted)
        full = np.asarray(solver.jacobian(), dtype=np.float64)
        rows = self._diffusive_rows()
        columns = list(solver.derivative_parameter_names)
        for name in accepted:
            jac[:, names.index(name)] = full[rows, columns.index(name)]
        return accepted


class TransientStudy(_Study):
    """Uncertainty of a transient: the highest and lowest temperature of each output.

    The transient runs from ``start_time`` to ``end_time`` with ``time_step``,
    the temperatures read every ``output_interval``; each run starts from the
    temperatures the model holds when the analysis starts. The key model
    outputs are ``T_max`` and ``T_min`` of each output node over ``window``
    (two times, both included), by default every output time after
    ``start_time`` (the start state is an input, not a prediction).

    ``settings`` (a :class:`pycanha.solvers.Settings`) are applied to the
    Crank-Nicolson and JacobianPropagation solvers the study creates.
    """

    def __init__(
        self,
        model: ThermalModel,
        parameters: Sequence[UncertainParameter],
        outputs: Sequence[int | str] | None = None,
        *,
        start_time: float,
        end_time: float,
        time_step: float,
        output_interval: float,
        window: tuple[float, float] | None = None,
        settings: Any = None,
    ) -> None:
        super().__init__(model, parameters, outputs, settings)
        if not end_time > start_time:
            msg = "end_time must be after start_time"
            raise ValueError(msg)
        self._times = (float(start_time), float(end_time), float(time_step), float(output_interval))
        if window is not None and not window[1] >= window[0]:
            msg = "window must be (first time, last time)"
            raise ValueError(msg)
        self._window = window
        self._solver: Any = None
        self._base: NDArray[np.float64] | None = None
        self._history: NDArray[np.float64] | None = None
        self._mask: NDArray[np.bool_] | None = None
        self._window_times: NDArray[np.float64] = np.empty(0)

    @property
    def kmos(self) -> tuple[Kmo, ...]:
        return tuple(Kmo("T_max", n) for n in self._output_names) + tuple(
            Kmo("T_min", n) for n in self._output_names
        )

    def _configure(self, solver: Any, name: str, *, propagation: bool = False) -> None:
        if self._settings is not None:
            settings = self._settings
            if propagation:
                # JacobianPropagation refactorizes every step: the reuse settings do not apply.
                from ..solvers import Settings  # noqa: PLC0415

                settings = Settings(settings)
                for field_name in ("reuse_factors", "reuse_tolerance", "solver_type"):
                    if settings.is_set(field_name):
                        settings.unset(field_name)
            solver.set_settings(settings)
        solver.set_simulation_time(*self._times)
        solver.output_name = name

    def _history_of(self, output_model: Any) -> NDArray[np.float64]:
        """Temperatures of the outputs at the window's times (rows: times)."""
        times = np.asarray(output_model.T.times, dtype=np.float64)
        values = np.asarray(output_model.T.values, dtype=np.float64)
        order = {int(k): i for i, k in enumerate(node_keys.columns(output_model))}
        columns = [order[n] for n in self._outputs]
        if self._mask is None:
            # Output times are sums of time steps: compare them with a tolerance.
            eps = 1e-9 * max(1.0, abs(self._times[1] - self._times[0]))
            if self._window is None:
                mask = times > self._times[0] + eps
            else:
                mask = (times >= self._window[0] - eps) & (times <= self._window[1] + eps)
            if not np.any(mask):
                msg = "no output time falls in the window"
                raise ValueError(msg)
            self._mask = mask
            self._window_times = times[mask]
        inside: NDArray[np.float64] = values[np.ix_(self._mask, np.asarray(columns, dtype=np.intp))]
        return inside

    @staticmethod
    def _extremes(history: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.concatenate((np.max(history, axis=-2), np.min(history, axis=-2)), axis=-1)

    def _open(self, nominal: NDArray[np.float64]) -> None:
        from ..solvers.transient import CrankNicolson  # noqa: PLC0415

        self._mask = None
        solver = CrankNicolson(self._model.tmm)
        self._configure(solver, f"{self._tag}_transient")
        solver.initialize()
        self._solver = solver
        history = self._history_at(nominal)
        if history is None:
            self._close()
            msg = "the nominal transient did not solve"
            raise RuntimeError(msg)
        self._history = history
        self._base = self._extremes(history)

    def _history_at(self, values: NDArray[np.float64]) -> NDArray[np.float64] | None:
        self._start_from(self._found, values)
        try:
            self._solver.solve()
        except RuntimeError:
            return None
        history = self._history_of(self._solver.output_model)
        return history if np.all(np.isfinite(history)) else None

    def _close(self) -> None:
        if self._solver is not None:
            self._solver.deinitialize()
        self._solver = None
        self._history = None
        self._base = None
        models = self._model.tmm.thermal_data.models
        for suffix in ("_transient", "_jacobian"):
            name = f"{self._tag}{suffix}"
            if models.has_model(name):
                models.remove_model(name)

    def _nominal_outputs(self) -> NDArray[np.float64]:
        assert self._base is not None  # noqa: S101 - set by _open
        return self._base.copy()

    def _direct(self, values: NDArray[np.float64]) -> NDArray[np.float64] | None:
        history = self._history_at(values)
        return None if history is None else self._extremes(history)

    def _linear(
        self,
        nominal: NDArray[np.float64],
        ranges: tuple[Range, ...],
        derivatives: Derivatives,
        fd_step: float,
    ) -> _Linear:
        names = [p.name for p in self._parameters]
        assert self._history is not None  # noqa: S101 - set by _open
        history = self._history
        jac = np.zeros((*history.shape, len(names)))
        sources: dict[str, str] = {}
        if self._core_derives(derivatives):
            core = self._propagated(nominal, names, derivatives, jac)
            sources.update(dict.fromkeys(core, "core"))
        steps = self._fd_steps(ranges, fd_step)
        for i, name in enumerate(names):
            if name in sources:
                continue
            sources[name] = "finite-difference"
            h = steps[i]
            if h == 0.0:
                continue
            hi = nominal.copy()
            lo = nominal.copy()
            hi[i] += h
            lo[i] -= h
            up = self._history_at(hi)
            down = self._history_at(lo)
            if up is None or down is None:
                msg = f"the model did not solve around the nominal value of {name!r}"
                raise RuntimeError(msg)
            jac[..., i] = (up - down) / (2.0 * h)
        self._apply(nominal)
        extremes = self._extremes

        def evaluate(delta: NDArray[np.float64]) -> NDArray[np.float64]:
            out = np.empty((delta.shape[0], 2 * history.shape[1]))
            per_chunk = max(1, int(2e7 // max(1, history.size)))
            for first in range(0, delta.shape[0], per_chunk):
                block = delta[first : first + per_chunk]
                curves = history[None, :, :] + np.einsum("tmp,np->ntm", jac, block)
                out[first : first + per_chunk] = extremes(curves)
            return out

        return _Linear(evaluate, self._extremes(history), sources)

    def _propagated(
        self,
        nominal: NDArray[np.float64],
        names: list[str],
        derivatives: Derivatives,
        jac: NDArray[np.float64],
    ) -> list[str]:
        """Fill ``jac`` from a JacobianPropagation run; the parameters it took."""
        from ..solvers.sensitivity import JacobianPropagation  # noqa: PLC0415

        solver = JacobianPropagation(self._model.tmm)
        self._configure(solver, f"{self._tag}_jacobian", propagation=True)

        def probe(subset: Sequence[str]) -> bool:
            self._select_derivatives(subset)
            try:
                solver.initialize()
            except ValueError:
                return False
            solver.deinitialize()
            return True

        try:
            accepted = self._accepted(names, probe)
            if derivatives == "core" and len(accepted) != len(names):
                refused = [n for n in names if n not in accepted]
                msg = f"pycanha-core gives no derivative for {refused}"
                raise RuntimeError(msg)
            if not accepted:
                return []
            self._select_derivatives(accepted)
            self._start_from(self._found, nominal)
            solver.initialize()
            solver.solve()
            output = solver.output_model
            series = output.jacobian
            times = np.asarray(series.times, dtype=np.float64)
            rows = self._diffusive_rows()
            columns = list(solver.derivative_parameter_names)
            # The derivatives at the times of the nominal run's window.
            positions = [int(np.argmin(np.abs(times - t))) for t in self._window_times]
            for k, pos in enumerate(positions):
                matrix = np.asarray(series.at(pos), dtype=np.float64)
                for name in accepted:
                    jac[k, :, names.index(name)] = matrix[rows, columns.index(name)]
        finally:
            solver.deinitialize()
        return accepted
