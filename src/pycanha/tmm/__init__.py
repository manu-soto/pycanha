"""Thermal Mathematical Model subpackage."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pycanha_core.tmm import (
        MAX_NODE_NUM,
        MAX_NUM_NODES,
        MAX_SUBMODEL_ID,
        MIN_NODE_NUM,
        ROOT_SUBMODEL,
        BulkReport,
        CouplingBlock,
        CouplingMerge,
        CouplingSm,
        CouplingSources,
        DataModel,
        DataModelAttribute,
        DataModelStore,
        DataTableStore,
        DenseMatrixTimeSeries,
        DenseTimeSeries,
        EntitiesHelper,
        ExistingCouplingOptions,
        ExistingCouplingReport,
        ExistingDataOptions,
        ExistingDataReport,
        ExistingValues,
        ExtrapolationMethod,
        FlattenMapping,
        InterpolationMethod,
        LookupTable1D,
        LookupTableVec1D,
        LostItems,
        ModelStatus,
        NamedConstants,
        NodeAttribute,
        NodeOwners,
        NodeQuantity,
        NodeSources,
        SharedNodes,
        SparseTimeSeries,
        StructureVersions,
        SubmodelRegistry,
        is_valid_node_num,
        node_key_in_submodel,
        node_key_make,
        node_key_number,
        node_key_number_bias,
        node_key_number_bits,
        node_key_range,
        node_key_submodel,
        node_key_submodel_base,
        quantity_of,
        read_tmd_transient,
    )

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
    "MAX_NUM_NODES",
    "MAX_SUBMODEL_ID",
    "MIN_NODE_NUM",
    "ROOT_SUBMODEL",
    "BulkReport",
    "ConductiveCouplings",
    "Coupling",
    "CouplingBlock",
    "CouplingMatrices",
    "CouplingMerge",
    "CouplingSm",
    "CouplingSources",
    "Couplings",
    "DataModel",
    "DataModelAttribute",
    "DataModelStore",
    "DataTableStore",
    "DenseMatrixTimeSeries",
    "DenseTimeSeries",
    "EntitiesHelper",
    "ExistingCouplingOptions",
    "ExistingCouplingReport",
    "ExistingDataOptions",
    "ExistingDataReport",
    "ExistingValues",
    "ExtrapolationMethod",
    "FlattenMapping",
    "InterpolationMethod",
    "LookupTable1D",
    "LookupTableVec1D",
    "LostItems",
    "ModelStatus",
    "NamedConstants",
    "Node",
    "NodeAttribute",
    "NodeOwners",
    "NodeQuantity",
    "NodeSources",
    "NodeType",
    "Nodes",
    "RadiativeCouplings",
    "SharedNodes",
    "SparseTimeSeries",
    "StructureVersions",
    "SubmodelRegistry",
    "ThermalData",
    "ThermalMathematicalModel",
    "ThermalNetwork",
    "is_valid_node_num",
    "node_key_in_submodel",
    "node_key_make",
    "node_key_number",
    "node_key_number_bias",
    "node_key_number_bits",
    "node_key_range",
    "node_key_submodel",
    "node_key_submodel_base",
    "quantity_of",
    "read_tmd_transient",
]

# Names re-exported verbatim from the compiled pycanha_core.tmm module (lookup
# tables, interpolation enums, the transient ESATAN reader, the bulk-call report
# and selectors, the structure versions, submodels and node keys, and what a
# rebuild does with the values a model already has).
_CORE_TMM_EXPORTS = frozenset(
    {
        "BulkReport",
        "CouplingBlock",
        "CouplingMerge",
        "CouplingSm",
        "CouplingSources",
        "DataModel",
        "DataModelAttribute",
        "DataModelStore",
        "DataTableStore",
        "DenseMatrixTimeSeries",
        "DenseTimeSeries",
        "EntitiesHelper",
        "ExistingCouplingOptions",
        "ExistingCouplingReport",
        "ExistingDataOptions",
        "ExistingDataReport",
        "ExistingValues",
        "ExtrapolationMethod",
        "FlattenMapping",
        "InterpolationMethod",
        "LookupTable1D",
        "LookupTableVec1D",
        "LostItems",
        "MAX_NODE_NUM",
        "MAX_NUM_NODES",
        "MAX_SUBMODEL_ID",
        "MIN_NODE_NUM",
        "ModelStatus",
        "NamedConstants",
        "NodeAttribute",
        "NodeOwners",
        "NodeQuantity",
        "NodeSources",
        "ROOT_SUBMODEL",
        "SharedNodes",
        "SparseTimeSeries",
        "StructureVersions",
        "SubmodelRegistry",
        "is_valid_node_num",
        "node_key_in_submodel",
        "node_key_make",
        "node_key_number",
        "node_key_number_bias",
        "node_key_number_bits",
        "node_key_range",
        "node_key_submodel",
        "node_key_submodel_base",
        "quantity_of",
        "read_tmd_transient",
    }
)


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
    }

    if name in _CORE_TMM_EXPORTS:
        value = getattr(import_module("pycanha_core").tmm, name)
        globals()[name] = value
        return value

    if name not in module_exports:
        msg = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(msg)

    module_name, attr_name = module_exports[name]
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value
