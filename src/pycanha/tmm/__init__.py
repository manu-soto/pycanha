"""Thermal Mathematical Model subpackage."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pycanha_core.tmm import (
        MAX_NODE_NUM,
        MAX_SUBMODEL_ID,
        MIN_NODE_NUM,
        ROOT_SUBMODEL,
        BulkReport,
        CouplingMerge,
        CouplingSm,
        DataModel,
        DataModelAttribute,
        DataModelStore,
        DataTableStore,
        DenseMatrixTimeSeries,
        DenseTimeSeries,
        EntitiesHelper,
        ExtrapolationMethod,
        FlattenMapping,
        HeaterLoad,
        HeaterNodes,
        Heaters,
        HeaterStatus,
        InterpolationMethod,
        LookupTable1D,
        LookupTableVec1D,
        MeasureMethod,
        NamedConstants,
        NodeAttribute,
        OneWayCouplings,
        PidHeater,
        PowerDependence,
        SparseTimeSeries,
        SteadyMode,
        StructureVersions,
        ThermostatHeater,
        TransientMode,
        node_key,
        node_key_number,
        node_key_submodel,
        read_tmd_transient,
    )

    from . import keys
    from .conductivecouplings import ConductiveCouplings
    from .coupling import Coupling
    from .couplingmatrices import CouplingMatrices
    from .couplings import Couplings
    from .node import Node, NodeType
    from .nodes import Nodes
    from .radiativecouplings import RadiativeCouplings
    from .thermaldata import ThermalData
    from .thermalmathematicalmodel import ThermalMathematicalModel
    from .thermalnetwork import ThermalNetwork

__all__ = [
    "MAX_NODE_NUM",
    "MAX_SUBMODEL_ID",
    "MIN_NODE_NUM",
    "ROOT_SUBMODEL",
    "BulkReport",
    "ConductiveCouplings",
    "Coupling",
    "CouplingMatrices",
    "CouplingMerge",
    "CouplingSm",
    "Couplings",
    "DataModel",
    "DataModelAttribute",
    "DataModelStore",
    "DataTableStore",
    "DenseMatrixTimeSeries",
    "DenseTimeSeries",
    "EntitiesHelper",
    "ExtrapolationMethod",
    "FlattenMapping",
    "HeaterLoad",
    "HeaterNodes",
    "HeaterStatus",
    "Heaters",
    "InterpolationMethod",
    "LookupTable1D",
    "LookupTableVec1D",
    "MeasureMethod",
    "NamedConstants",
    "Node",
    "NodeAttribute",
    "NodeType",
    "Nodes",
    "OneWayCouplings",
    "PidHeater",
    "PowerDependence",
    "RadiativeCouplings",
    "SparseTimeSeries",
    "SteadyMode",
    "StructureVersions",
    "ThermalData",
    "ThermalMathematicalModel",
    "ThermalNetwork",
    "ThermostatHeater",
    "TransientMode",
    "keys",
    "node_key",
    "node_key_number",
    "node_key_submodel",
    "read_tmd_transient",
]

# Types re-exported verbatim from the compiled pycanha_core.tmm module
# (lookup tables, interpolation enums, the
# transient ESATAN reader, the bulk-call report and selectors, the structure
# versions and the one-way couplings, which the model creates itself, and
# the native heaters).
_CORE_TMM_EXPORTS = frozenset(
    {
        "BulkReport",
        "CouplingMerge",
        "CouplingSm",
        "DataModel",
        "DataModelAttribute",
        "DataModelStore",
        "DataTableStore",
        "DenseMatrixTimeSeries",
        "DenseTimeSeries",
        "EntitiesHelper",
        "ExtrapolationMethod",
        "FlattenMapping",
        "HeaterLoad",
        "HeaterNodes",
        "Heaters",
        "HeaterStatus",
        "InterpolationMethod",
        "LookupTable1D",
        "LookupTableVec1D",
        "MAX_NODE_NUM",
        "MAX_SUBMODEL_ID",
        "MeasureMethod",
        "MIN_NODE_NUM",
        "NamedConstants",
        "node_key",
        "node_key_number",
        "node_key_submodel",
        "NodeAttribute",
        "OneWayCouplings",
        "PidHeater",
        "PowerDependence",
        "read_tmd_transient",
        "ROOT_SUBMODEL",
        "SparseTimeSeries",
        "SteadyMode",
        "StructureVersions",
        "ThermostatHeater",
        "TransientMode",
    }
)


# Types of pycanha-core 0.24 and what replaces them.
_REMOVED = {
    "TimeVariable": "a table of the parameters evaluated at time, parameters.table(name)",
    "TemperatureVariable": "a table of the parameters, parameters.table(name)",
}


def __getattr__(name: str) -> Any:
    # Resolve public symbols lazily so package-level re-exports do not trigger
    # circular imports during initialization of the tmm and parameters modules.
    module_exports = {
        "ConductiveCouplings": (".conductivecouplings", "ConductiveCouplings"),
        "Coupling": (".coupling", "Coupling"),
        "CouplingMatrices": (".couplingmatrices", "CouplingMatrices"),
        "Couplings": (".couplings", "Couplings"),
        "Node": (".node", "Node"),
        "NodeType": (".node", "NodeType"),
        "Nodes": (".nodes", "Nodes"),
        "RadiativeCouplings": (".radiativecouplings", "RadiativeCouplings"),
        "ThermalData": (".thermaldata", "ThermalData"),
        "ThermalMathematicalModel": (".thermalmathematicalmodel", "ThermalMathematicalModel"),
        "ThermalNetwork": (".thermalnetwork", "ThermalNetwork"),
        "keys": (".keys", None),
    }

    if name in _CORE_TMM_EXPORTS:
        value = getattr(import_module("pycanha_core").tmm, name)
        globals()[name] = value
        return value

    if name in _REMOVED:
        msg = f"{name} was removed with pycanha-core 0.25: use {_REMOVED[name]}"
        raise AttributeError(msg)
    if name not in module_exports:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)

    module_name, attr_name = module_exports[name]
    module = import_module(module_name, __name__)
    value = module if attr_name is None else getattr(module, attr_name)
    globals()[name] = value
    return value
