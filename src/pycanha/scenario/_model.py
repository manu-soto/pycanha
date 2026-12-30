"""A thermal model as the values of a JSON file, and the model back from them."""

from __future__ import annotations

import math
from collections import defaultdict
from enum import Enum
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pycanha_core as pcc

from .. import log
from ..thermalmodel import ThermalModel
from ..tmm import keys as node_keys

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    Labels = Sequence[int | str]

#: Who makes a value, by name.
_MAKERS: Final = dict(pcc.parameters.Origin.__members__)
#: The attributes of the nodes in the file, by name.
_ATTRIBUTES: Final = dict(pcc.tmm.NodeAttribute.__members__)
#: Who adds a node to the model, by who made it.
_NODE_MAKERS: Final = {
    "USER": pcc.parameters.Origin.USER,
    "FILE": pcc.parameters.Origin.ESATAN_TMM_READER,
    "GENERATED": pcc.parameters.Origin.CONDUCTION_BUILDER,
}
#: The names of the couplings in the file, by what a formula calls them.
_COUPLINGS: Final = {"GL": "conductive", "GR": "radiative", "GF": "one_way"}
#: The attributes that no formula sets.
_ALWAYS_GIVEN: Final = ("A", "FX", "FY", "FZ", "EPS", "APH")
#: What adding to a model something that is not as it should be may raise.
_ERRORS: Final = (
    ArithmeticError,
    AttributeError,
    LookupError,
    RuntimeError,
    TypeError,
    ValueError,
)
#: The heaters of the core, which not every version of it has.
_HEATERS: Final = {
    name: getattr(pcc.tmm, name)
    for name in ("ThermostatHeater", "PidHeater")
    if hasattr(pcc.tmm, name)
}


# ----------------------------------------------------------------------------- to the file


def encoded(model: pcc.tmm.ThermalModel | pcc.tmm.ThermalMathematicalModel) -> dict[str, Any]:
    """Everything the file keeps of ``model``, and in ``left_out`` what it cannot.

    It is read back here, so that no file is written that could not be read.
    """
    tmm = model.tmm if isinstance(model, pcc.tmm.ThermalModel) else model
    saved = {
        "name": model.name,
        "tmm_name": tmm.name,
        "left_out": _left_out(model, tmm),
        "time": tmm.time,
        "stefan_boltzmann": tmm.stefan_boltzmann,
        "submodels": [tmm.submodel_name(s) for s in tmm.submodel_ids() if s != node_keys.ROOT],
        "nodes": _nodes(tmm),
        "conductive": _couplings(tmm, tmm.conductive_couplings),
        "radiative": _couplings(tmm, tmm.radiative_couplings),
        "one_way": _one_way(tmm),
        "parameters": _parameters(tmm.parameters),
        "tables": [_table(tmm.parameters.table(name)) for name in tmm.parameters.table_names()],
        "formulas_active": tmm.formulas.active,
        "formulas": _formulas(tmm),
        "derivative_parameters": [
            name for name in _with_derivatives(tmm) if tmm.parameters.contains(name)
        ],
        "heaters_active": tmm.heaters.active,
        "heaters": [_heater(tmm.heaters, name) for name in tmm.heaters.names],
    }
    try:
        _decoded(saved)
    except _ERRORS as error:
        msg = f"the model cannot be saved, since it could not be read back: {error}"
        raise ValueError(msg) from error
    return saved


def _with_derivatives(tmm: pcc.tmm.ThermalMathematicalModel) -> list[str]:
    return list(tmm.formulas.parameters_with_derivatives.parameter_names)


def _left_out(model: Any, tmm: pcc.tmm.ThermalMathematicalModel) -> list[str]:
    """What the model has and the file cannot keep, in words."""
    found = [
        f"the formula of {formula.entity.string_representation()}, a Python function"
        for formula in tmm.formulas.formulas
        if not isinstance(formula, pcc.parameters.ExpressionFormula)
    ]
    hooks = ("solver_loop", "time_change", "after_timestep")
    if tmm is not model:
        found += [
            f"the callback {hook}" for hook in hooks if getattr(model.callbacks, hook) is not None
        ]
    for hook in ("solver_loop", "transient_time_change", "transient_after_timestep"):
        function = getattr(tmm, f"python_extern_callback_{hook}")
        # That of the model itself is not a Python function.
        if function is not None and type(function).__module__ != "nanobind":
            found.append(f"the callback {hook} of the tmm")
    if tmm.one_way_couplings.num_couplings and tmm.nodes.has_submodel_nodes():
        found.append("the one-way couplings, which nothing lists while a submodel has nodes")
    found += [f"the table {name} of thermal_data" for name in tmm.thermal_data.tables.table_names]
    found += [
        f"the derivatives with respect to {name}, which is no parameter now"
        for name in _with_derivatives(tmm)
        if not tmm.parameters.contains(name)
    ]
    for name in tmm.heaters.names:
        thermostat, status = tmm.heaters.thermostat(name), tmm.heaters.status(name)
        if (
            thermostat is not None
            and thermostat.transient_mode == pcc.tmm.TransientMode.ON_OFF
            and status.evaluated
            and status.on != thermostat.initially_on
        ):
            now, then = ("on", "off") if status.on else ("off", "on")
            found.append(f"that the heater {name} is {now}: a transient will start with it {then}")
    gmm = getattr(model, "gmm", None)
    if gmm is not None and (
        gmm.children
        or gmm.lumped_solids
        or gmm.edge_interfaces
        or gmm.non_geometric_nodes
        or gmm.temperature_tables
    ):
        found.append("the geometry")
    return found


def _with_maker(row: list[Any], maker: str) -> list[Any]:
    """``row`` and who made it, which goes without saying when it is the user."""
    return row if maker == "USER" else [*row, maker]


def _numbers(values: NDArray[np.float64]) -> list[float | str]:
    """The values as JSON numbers; JSON has none for those that are not finite: their text."""
    listed: list[float | str] = values.tolist()
    if not np.isfinite(values).all():
        listed = [v if math.isfinite(v) else repr(v) for v in values.tolist()]
    return listed


def _labels(tmm: pcc.tmm.ThermalMathematicalModel, keys: NDArray[np.int64]) -> Labels:
    """Each node as in the text of a formula: ``12``, or ``"panel:5"`` in a submodel."""
    numbers, submodels = node_keys.split_arrays(keys)
    if not submodels.any():
        listed: list[int] = numbers.tolist()
        return listed
    names = {s: f"{tmm.submodel_name(s)}:" for s in np.unique(submodels).tolist() if s}
    pairs = zip(numbers.tolist(), submodels.tolist(), strict=True)
    return [f"{names[s]}{n}" if s else n for n, s in pairs]


def _nodes(tmm: pcc.tmm.ThermalMathematicalModel) -> dict[str, Any]:
    """The nodes, one row each; an attribute that nobody gave is not in the columns."""
    nodes, sources = tmm.nodes, tmm.nodes.sources()
    count = nodes.num_nodes
    owners = [sources.owners(i) for i in range(count)]
    columns: dict[str, Sequence[Any]] = {
        "node": _labels(tmm, np.asarray(nodes.node_keys(), dtype=np.int64)),
        "type": ["DIFFUSIVE"] * nodes.num_diff_nodes + ["BOUNDARY"] * nodes.num_bound_nodes,
        "made_by": ["USER" if o.user else "FILE" if o.file else "GENERATED" for o in owners],
    }
    makers: dict[str, str | list[str]] = {}
    for name, attribute in _ATTRIBUTES.items():
        values = np.asarray(nodes.get_values(attribute), dtype=np.float64)
        quantity = pcc.tmm.quantity_of(attribute)
        made = [sources.origin(quantity, i).name for i in range(count)]
        if name in _ALWAYS_GIVEN:
            # Given during a solve, which leaves no maker, by a callback of the user.
            pairs = zip(made, values.tolist(), strict=True)
            made = ["USER" if maker == "NONE" and value else maker for maker, value in pairs]
        if values.any() or set(made) - {"NONE"}:
            columns[name] = _numbers(values)
            makers[name] = made[0] if len(set(made)) == 1 else made
    rows = [list(row) for row in zip(*columns.values(), strict=True)]
    return {"columns": list(columns), "makers": makers, "rows": rows}


def _couplings(tmm: pcc.tmm.ThermalMathematicalModel, couplings: Any) -> list[list[Any]]:
    first, second, values = node_keys.coupling_keys(couplings)
    matrices, block = couplings.matrices(), pcc.tmm.CouplingBlock
    made = [matrices.sources(b).laid_out() for b in (block.DD, block.DB, block.BB)]
    names = {int(origin.value): name for name, origin in _MAKERS.items()}
    rows = zip(_labels(tmm, first), _labels(tmm, second), _numbers(values), strict=True)
    return [
        _with_maker(list(row), names[maker])
        for row, maker in zip(rows, np.concatenate(made).tolist(), strict=True)
    ]


def _one_way(tmm: pcc.tmm.ThermalMathematicalModel) -> list[list[Any]]:
    """The one-way couplings, which are between nodes that are in no submodel."""
    if tmm.nodes.has_submodel_nodes():
        # Then the core lists none, nor solves a model that has any.
        return []
    upstream, downstream, values = tmm.one_way_couplings.to_arrays()
    rows = zip(upstream.tolist(), downstream.tolist(), _numbers(values), strict=True)
    return [list(row) for row in rows]


def _parameters(parameters: pcc.parameters.Parameters) -> dict[str, Any]:
    saved = {}
    for name, value in sorted(parameters.data.items()):
        if parameters.is_internal_parameter(name):
            continue
        saved[name] = value
        if isinstance(value, np.ndarray):
            saved[name] = {
                "type": value.dtype.name,
                "shape": list(value.shape),
                "array": [_numbers(row) for row in value],
            }
        elif isinstance(value, float) and not math.isfinite(value):
            saved[name] = {"float": repr(value)}
    return saved


def _formulas(tmm: pcc.tmm.ThermalMathematicalModel) -> list[list[str]]:
    """The formulas in the order they run, each refused if its text does not give the same."""
    try:
        tmm.formulas.validate_for_execution()
    except RuntimeError as error:
        msg = f"the model cannot be saved until its formulas are right: {error}"
        raise ValueError(msg) from error
    rows = []
    for formula in tmm.formulas.formulas:
        if not isinstance(formula, pcc.parameters.ExpressionFormula):
            continue
        target, expression = formula.entity.string_representation(), formula.expression
        value = formula.get_value()
        try:
            again = tmm.formulas.create_formula(formula.entity, expression).get_value()
        except _ERRORS as error:
            msg = f"the formula of {target} could not be added again as {expression}: {error}"
            raise ValueError(msg) from error
        if not (
            math.isclose(value, again, rel_tol=1e-9) or (math.isnan(value) and math.isnan(again))
        ):
            # It goes on with a parameter that was renamed, and its text with the old name.
            msg = (
                f"the formula of {target} gives {value:.6g}, and its text, {expression}, "
                f"{again:.6g}: add it again if one of its parameters was renamed"
            )
            raise ValueError(msg)
        rows.append(_with_maker([target, expression], formula.origin.name))
    return rows


def _table(table: pcc.parameters.Table) -> dict[str, Any]:
    data = table.lookup_table
    return {
        "name": table.name,
        "evaluated_at": table.evaluated_at,
        "made_by": table.origin.name,
        "interpolation": data.interpolation_method.name,
        "extrapolation": data.extrapolation_method.name,
        "x": _numbers(np.asarray(data.x)),
        "y": _numbers(np.asarray(data.y)),
    }


def heater_settings(item: Any) -> dict[str, Any]:
    """Every setting of a heater, or of its nodes."""
    saved = {}
    for name in dir(item):
        if name.startswith("_"):
            continue
        value = getattr(item, name)
        if isinstance(value, pcc.tmm.HeaterNodes):
            value = heater_settings(value)
        elif isinstance(value, Enum):
            value = value.name
        elif isinstance(value, float) and not math.isfinite(value):
            value = repr(value)
        saved[name] = value
    return saved


def _heater(heaters: pcc.tmm.Heaters, name: str) -> dict[str, Any]:
    heater = heaters.thermostat(name) or heaters.pid(name)
    return {"name": name, "type": type(heater).__name__, **heater_settings(heater)}


# --------------------------------------------------------------------------- from the file


def decoded(saved: Mapping[str, Any], filepath: str | Path) -> ThermalModel:
    """The model that :func:`encoded` was given."""
    try:
        model, left_out = _decoded(saved), "; ".join(saved["left_out"])
    except _ERRORS as error:
        msg = f"the thermal model of {filepath!s} cannot be read: {type(error).__name__}: {error}"
        raise ValueError(msg) from error
    if left_out:
        log.warning(f"{filepath!s} does not have these of the model: {left_out}")
    return model


def _decoded(saved: Mapping[str, Any]) -> ThermalModel:
    model = ThermalModel(saved["name"])
    tmm = model.tmm
    tmm.name = saved["tmm_name"]
    tmm.stefan_boltzmann = saved["stefan_boltzmann"]
    submodels = {name: tmm.add_submodel(name) for name in saved["submodels"]}
    _add_nodes(tmm, submodels, saved["nodes"])
    for kind, name in _COUPLINGS.items():
        for maker, rows in _by_maker(saved[name], 3).items():
            _add_couplings(tmm, submodels, kind, _MAKERS[maker], rows)

    tmm.time = saved["time"]
    # The parameter time follows it, and with the formulas off it is all that this does.
    tmm.formulas.active = False
    tmm.callback_transient_time_change()
    _add_parameters(tmm.parameters, saved["parameters"])
    _add_tables(tmm.parameters, saved["tables"])
    _add_formulas(tmm, saved["formulas"])
    tmm.formulas.active = saved["formulas_active"]
    for name in saved["derivative_parameters"]:
        tmm.formulas.parameters_with_derivatives.add_parameter(name)
    for heater in saved["heaters"]:
        settings = dict(heater)
        name, kind = settings.pop("name"), settings.pop("type")
        if name in tmm.heaters.names:
            msg = f"the heater {name} is given twice"
            raise ValueError(msg)
        tmm.heaters.define(name, _filled(_HEATERS[kind](), settings))
    tmm.heaters.active = saved["heaters_active"]
    return model


def _floats(values: Iterable[float | str]) -> NDArray[np.float64]:
    return np.array([float(value) for value in values], dtype=np.float64)


def _split(
    submodels: Mapping[str, int], labels: Iterable[int | str]
) -> tuple[NDArray[np.int64], NDArray[np.uint16]]:
    """The numbers and the submodels of nodes as :func:`_labels` writes them."""
    pairs = []
    for label in labels:
        submodel, _, number = str(label).rpartition(":")
        if submodel and submodel not in submodels:
            msg = f"the node {label} is of no submodel of the model"
            raise ValueError(msg)
        pairs.append((int(number), submodels[submodel] if submodel else node_keys.ROOT))
    numbers, ids = zip(*pairs, strict=True)
    return np.array(numbers, dtype=np.int64), np.array(ids, dtype=np.uint16)


def _by_maker(rows: Iterable[list[Any]], width: int) -> dict[str, list[list[Any]]]:
    """The rows without their maker, by it."""
    found = defaultdict(list)
    for row in rows:
        found[row[width] if len(row) > width else "USER"].append(row[:width])
    return found


def _check(report: pcc.tmm.BulkReport, what: str) -> None:
    """Refuse what was not added as it is given."""
    if report.rejected or report.merged or report.kept:
        msg = f"there are {what}"
        raise ValueError(msg)


def _add_nodes(
    tmm: pcc.tmm.ThermalMathematicalModel, submodels: Mapping[str, int], saved: Mapping[str, Any]
) -> None:
    if not saved["rows"]:
        return
    columns = dict(zip(saved["columns"], zip(*saved["rows"], strict=True), strict=True))
    numbers, ids = _split(submodels, columns.pop("node"))
    kinds = np.array([*zip(columns.pop("type"), columns.pop("made_by"), strict=True)])
    for kind, maker in np.unique(kinds, axis=0).tolist():
        these = (kinds == (kind, maker)).all(axis=1)
        report = tmm.nodes.add_nodes(
            numbers[these],
            pcc.tmm.NodeType[kind],
            submodel=ids[these],
            source=_NODE_MAKERS[maker],
        )
        _check(report, "nodes given twice")
    for name, given in columns.items():
        values, attribute = _floats(given), _ATTRIBUTES[name]
        makers = np.broadcast_to(np.array(saved["makers"][name]), len(values))
        for maker in np.unique(makers).tolist():
            these = makers == maker
            if maker != "NONE":
                tmm.nodes.set_values(
                    attribute,
                    numbers[these],
                    values[these],
                    submodel=ids[these],
                    source=_MAKERS[maker],
                )
            else:
                these &= values != 0.0
                _set_by_nobody(tmm, name, numbers[these], ids[these], values[these])


def _add_couplings(
    tmm: pcc.tmm.ThermalMathematicalModel,
    submodels: Mapping[str, int],
    kind: str,
    maker: pcc.parameters.Origin,
    rows: list[list[Any]],
) -> None:
    first, second, given = zip(*rows, strict=True)
    (n_1, s_1), (n_2, s_2) = _split(submodels, first), _split(submodels, second)
    values = _floats(given)
    # A formula may have left a value that is refused from anyone else.
    refused = ~(np.isfinite(values) & (values >= 0.0))
    allowed = np.where(refused, 0.0, values)
    if kind == "GF":
        report = tmm.one_way_couplings.add_couplings(n_1, n_2, allowed)
    else:
        couplings = tmm.conductive_couplings if kind == "GL" else tmm.radiative_couplings
        report = couplings.add_couplings(
            n_1, n_2, allowed, submodel_1=s_1, submodel_2=s_2, source=maker
        )
    what = f"{_COUPLINGS[kind].replace('_', '-')} couplings"
    _check(report, f"{what} given twice, or of nodes that are not in the model")
    if refused.any():
        formulas = pcc.parameters.Formulas(tmm.network, tmm.parameters)
        for i in np.flatnonzero(refused).tolist():
            formulas.add_formula(tmm.entity(f"{kind}({first[i]},{second[i]})"), float(values[i]))
        formulas.apply_formulas()


def _set_by_nobody(
    tmm: pcc.tmm.ThermalMathematicalModel,
    name: str,
    numbers: NDArray[np.int64],
    ids: NDArray[np.uint16],
    values: NDArray[np.float64],
) -> None:
    """Give nodes the values that a solver, a formula or a heater left, which make no maker."""
    if not len(numbers):
        return
    formulas = pcc.parameters.Formulas(tmm.network, tmm.parameters)
    formulas.add_generated_formulas(
        pcc.parameters.Origin.ORBITAL_LOADS,
        pcc.parameters.FormulaTemplate(f"{name}{{n}}", "{v}"),
        [pcc.parameters.NodeSlot("n", numbers, submodels=ids)],
        [pcc.parameters.NumberSlot("v", values)],
    )
    formulas.apply_formulas()


def _add_parameters(parameters: pcc.parameters.Parameters, given: Mapping[str, Any]) -> None:
    for name, value in given.items():
        if parameters.contains(name):
            msg = f"the parameter {name} is given twice, or has the name of the time"
            raise ValueError(msg)
        plain = value
        if isinstance(value, dict) and "float" in value:
            plain = float(value["float"])
        elif isinstance(value, dict):
            plain = np.array(value["array"], dtype=value["type"]).reshape(value["shape"])
        parameters.add_parameter(name, plain)
        if not parameters.contains(name):
            msg = f"there can be no parameter {name}"
            raise ValueError(msg)


def _add_tables(parameters: pcc.parameters.Parameters, tables: Iterable[dict[str, Any]]) -> None:
    """Add the tables, each after the one it is evaluated at."""
    pending: dict[str, dict[str, Any]] = {}
    for table in tables:
        if pending.setdefault(table["name"].lower(), table) is not table:
            msg = f"the table {table['name']} is given twice"
            raise ValueError(msg)
    while pending:
        ready = [t for t in pending.values() if t["evaluated_at"].lower() not in pending]
        if not ready:
            msg = f"the tables {', '.join(pending)} are evaluated at one another"
            raise ValueError(msg)
        for saved in ready:
            del pending[saved["name"].lower()]
            data = pcc.tmm.LookupTable1D(
                _floats(saved["x"]),
                _floats(saved["y"]),
                pcc.tmm.InterpolationMethod[saved["interpolation"]],
                pcc.tmm.ExtrapolationMethod[saved["extrapolation"]],
            )
            given = (saved["name"], data, saved["evaluated_at"])
            if saved["made_by"] == "USER":
                parameters.add_table(*given)
            else:
                parameters.add_generated_table(_MAKERS[saved["made_by"]], *given)


def _add_formulas(tmm: pcc.tmm.ThermalMathematicalModel, rows: Iterable[list[Any]]) -> None:
    """Add the formulas in order, which is that in which they run."""
    for target, expression, *maker in rows:
        entity = tmm.entity(target)
        if not maker:
            tmm.formulas.add_formula(entity, expression)
            continue
        formula = pcc.parameters.GeneratedFormula(entity, expression)
        report = tmm.formulas.add_generated_formulas(_MAKERS[maker[0]], [formula])
        if report.added != 1:
            msg = (
                f"the formula of {target} is of {maker[0]}, which can add none there: there is "
                "another one, or the value was given by the user or by a file"
            )
            raise ValueError(msg)


def _filled(item: Any, saved: Mapping[str, Any]) -> Any:
    """``item``, a heater or its nodes, with every setting of ``saved``."""
    for name, value in saved.items():
        before = getattr(item, name)
        given = value
        if isinstance(before, pcc.tmm.HeaterNodes):
            given = _filled(before, value)
        elif isinstance(before, Enum):
            given = type(before)[value]
        elif isinstance(before, float):
            given = float(value)
        setattr(item, name, given)
    return item
