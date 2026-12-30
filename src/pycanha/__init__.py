"""PyCanha — Thermal analysis Python package built on pycanha-core."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pycanha_core as pcc

    from . import (
        conduction,
        correlation,
        flows,
        gmm,
        io,
        log,
        margins,
        materials,
        orbit,
        parameters,
        plot,
        radiative,
        scenario,
        solvers,
        tmm,
        uq,
    )
    from .thermalmodel import ThermalModel
    from .tmm.node import NodeType

    ACCELERATE_ENABLED = pcc.ACCELERATE_ENABLED
    LogLevel = pcc.LogLevel
    MKL_ENABLED = pcc.MKL_ENABLED
    application_threads = pcc.application_threads
    physical_cores = pcc.physical_cores
    print_package_info = pcc.print_package_info
    set_application_threads = pcc.set_application_threads
    set_solver_threads = pcc.set_solver_threads
    set_threads = pcc.set_threads
    solver_threads = pcc.solver_threads

try:
    __version__ = version("pycanha")
except PackageNotFoundError:  # pragma: no cover - a source tree that is not installed
    __version__ = "0+unknown"

__all__ = [
    "ACCELERATE_ENABLED",
    "MKL_ENABLED",
    "LogLevel",
    "NodeType",
    "ThermalModel",
    "application_threads",
    "conduction",
    "correlation",
    "flows",
    "gmm",
    "io",
    "log",
    "margins",
    "materials",
    "orbit",
    "parameters",
    "physical_cores",
    "plot",
    "print_package_info",
    "radiative",
    "scenario",
    "set_application_threads",
    "set_solver_threads",
    "set_threads",
    "solver_threads",
    "solvers",
    "tmm",
    "uq",
]


def __getattr__(name: str) -> Any:
    # Import subpackages on first access so importing pycanha does not eagerly
    # pull in both tmm and parameters while they are still importing each other.
    module_exports = {
        "conduction": ".conduction",
        "correlation": ".correlation",
        "flows": ".flows",
        "gmm": ".gmm",
        "io": ".io",
        "log": ".log",
        "margins": ".margins",
        "materials": ".materials",
        "orbit": ".orbit",
        "parameters": ".parameters",
        "plot": ".plot",
        "radiative": ".radiative",
        "scenario": ".scenario",
        "solvers": ".solvers",
        "tmm": ".tmm",
        "uq": ".uq",
    }

    if name in module_exports:
        module = import_module(module_exports[name], __name__)
        globals()[name] = module
        return module

    if name == "NodeType":
        node_type = import_module(".tmm.node", __name__).NodeType
        globals()[name] = node_type
        return node_type

    if name == "ThermalModel":
        thermal_model = import_module(".thermalmodel", __name__).ThermalModel
        globals()[name] = thermal_model
        return thermal_model

    # From the core as they are: the process-wide thread counts among them.
    root_exports = {
        "ACCELERATE_ENABLED",
        "LogLevel",
        "MKL_ENABLED",
        "application_threads",
        "physical_cores",
        "print_package_info",
        "set_application_threads",
        "set_solver_threads",
        "set_threads",
        "solver_threads",
    }

    if name in root_exports:
        value = getattr(import_module("pycanha_core"), name)
        globals()[name] = value
        return value

    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
