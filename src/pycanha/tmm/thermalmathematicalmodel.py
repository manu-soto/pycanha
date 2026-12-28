"""Top-level Thermal Mathematical Model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

import numpy as np
import pycanha_core as pcc

from pycanha.io import ESATANReader
from pycanha.parameters.formula import _deprecated
from pycanha.parameters.formulas import Formulas
from pycanha.parameters.parameters import Parameters
from pycanha.tmm.conductivecouplings import ConductiveCouplings
from pycanha.tmm.nodes import Nodes
from pycanha.tmm.radiativecouplings import RadiativeCouplings
from pycanha.tmm.thermaldata import ThermalData
from pycanha.tmm.thermalnetwork import ThermalNetwork

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

InterpolationMethod = pcc.tmm.InterpolationMethod
ExtrapolationMethod = pcc.tmm.ExtrapolationMethod
LookupTable1D = pcc.tmm.LookupTable1D


def _as_1d(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.ndim != 1:
        msg = f"expected a 1-D sequence, got shape {array.shape}"
        raise ValueError(msg)
    return array


class ThermalMathematicalModel(pcc.tmm.ThermalMathematicalModel):
    def __init__(
        self,
        name: str = "",
        nodes: Nodes | None = None,
        conductive: ConductiveCouplings | None = None,
        radiative: RadiativeCouplings | None = None,
        parameters: Parameters | None = None,
        formulas: Formulas | None = None,
        thermal_data: ThermalData | None = None,
    ) -> None:
        if nodes is None and (conductive is not None or radiative is not None):
            msg = "nodes must be provided when reusing coupling containers"
            raise ValueError(msg)

        nodes = nodes if nodes is not None else Nodes()
        conductive = conductive if conductive is not None else ConductiveCouplings(nodes)
        radiative = radiative if radiative is not None else RadiativeCouplings(nodes)
        parameters = parameters if parameters is not None else Parameters()
        network = ThermalNetwork(nodes, conductive, radiative)
        formulas = formulas if formulas is not None else Formulas(network, parameters)
        thermal_data = thermal_data if thermal_data is not None else ThermalData(network)

        if hasattr(conductive, "_nodes") and conductive._nodes is not nodes:
            msg = "conductive couplings must reference the same nodes container"
            raise ValueError(msg)
        if hasattr(radiative, "_nodes") and radiative._nodes is not nodes:
            msg = "radiative couplings must reference the same nodes container"
            raise ValueError(msg)

        self._nodes = nodes
        self._conductive = conductive
        self._radiative = radiative
        self._network = network
        self._parameters = parameters
        self._formulas = formulas
        self._thermal_data = thermal_data

        formulas.associate(network, parameters)
        thermal_data.associate(network)

        super().__init__(
            name,
            network,
            parameters,
            formulas,
            thermal_data,
        )

        self._root_model: object = self
        self._formulas._bind_model(self)

    # The compiled base declares the pycanha-core class, without the general
    # formulas; the base getter returns this same object.
    @property
    def formulas(self) -> Formulas:
        return self._formulas

    def _set_root_model(self, root_model: object) -> None:
        self._root_model = root_model
        self._formulas._bind_model(root_model)

    def read_tmd(
        self,
        filepath: str,
        verbose: bool = False,
        **kwargs: object,
    ) -> None:
        engine = kwargs.pop("engine", "python")
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            msg = f"Unexpected keyword arguments: {unexpected}"
            raise TypeError(msg)

        if not isinstance(engine, str):
            msg = "engine must be a string"
            raise TypeError(msg)

        ESATANReader(self).read_tmd(filepath, engine=engine, verbose=verbose)

    def load_tmd(
        self,
        filepath: str,
        *,
        engine: str = "python",
        verbose: bool = False,
    ) -> Self:
        self.read_tmd(filepath, engine=engine, verbose=verbose)
        return self

    def add_time_variable(
        self,
        name: str,
        x_data: npt.ArrayLike,
        y_data: npt.ArrayLike,
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR,
        extrapolation: ExtrapolationMethod = ExtrapolationMethod.CONSTANT,
    ) -> None:
        """Add a table of time whose value formulas read as the parameter ``name``.

        A table of the parameters evaluated at ``time``: it is looked up at
        every callback and its value is published as a parameter with the
        table's name (see ``parameters.add_table``). Accepts any array-like for
        ``x_data`` / ``y_data`` (coerced to float64).

        The ``time`` parameter follows ``self.time`` in the callbacks only:
        outside a solve, ``callback_solver_loop()`` after setting ``self.time``
        publishes the value at that time and applies the formulas.
        """
        table = LookupTable1D(_as_1d(x_data), _as_1d(y_data), interpolation, extrapolation)
        self.parameters.add_table(name, table, "time")

    def add_temperature_variable(
        self,
        name: str,
        x_data: npt.ArrayLike,
        y_data: npt.ArrayLike,
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR,
        extrapolation: ExtrapolationMethod = ExtrapolationMethod.CONSTANT,
    ) -> None:
        """Add a table of temperature that formulas call as ``name(T)``.

        A table of the parameters (see ``parameters.add_table``), e.g. a
        conductivity in ``GL(1,2) = 0.01 * name((T1 + T2) / 2)``. Accepts any
        array-like for ``x_data`` / ``y_data`` (coerced to float64).
        """
        table = LookupTable1D(_as_1d(x_data), _as_1d(y_data), interpolation, extrapolation)
        self.parameters.add_table(name, table)

    # Names of pycanha 0.24, kept for scripts written against it: the variables
    # are tables of the parameters now.

    def has_time_variable(self, name: str) -> bool:
        _deprecated("has_time_variable", "parameters.has_table(name)")
        return bool(self.parameters.has_table(name))

    def get_time_variable(self, name: str) -> pcc.parameters.Table:
        _deprecated("get_time_variable", "parameters.table(name)")
        return self.parameters.table(name)

    def remove_time_variable(self, name: str) -> None:
        _deprecated("remove_time_variable", "parameters.remove_table(name)")
        self.parameters.remove_table(name)

    def has_temperature_variable(self, name: str) -> bool:
        _deprecated("has_temperature_variable", "parameters.has_table(name)")
        return bool(self.parameters.has_table(name))

    def get_temperature_variable(self, name: str) -> pcc.parameters.Table:
        _deprecated("get_temperature_variable", "parameters.table(name)")
        return self.parameters.table(name)

    def remove_temperature_variable(self, name: str) -> None:
        _deprecated("remove_temperature_variable", "parameters.remove_table(name)")
        self.parameters.remove_table(name)

    def read_tmd_transient(
        self,
        filepath: str,
        model_name: str = "transient",
        *,
        overwrite: bool = False,
        attributes: Sequence[pcc.tmm.DataModelAttribute] | None = None,
    ) -> list[int]:
        """Read ESATAN TMD transient results into a named DataModel.

        Returns the list of node numbers found in the file.
        """
        thermal_data = self.thermal_data
        if attributes is None:
            return pcc.tmm.read_tmd_transient(filepath, thermal_data, model_name, overwrite)
        return pcc.tmm.read_tmd_transient(
            filepath, thermal_data, model_name, overwrite, list(attributes)
        )

    @classmethod
    def from_esatan_tmd(
        cls,
        filepath: str,
        name: str = "",
        *,
        engine: str = "python",
        verbose: bool = False,
    ) -> Self:
        model = cls(name=name)
        return model.load_tmd(filepath, engine=engine, verbose=verbose)
