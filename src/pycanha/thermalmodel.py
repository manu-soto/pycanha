"""Top-level thermal model owner."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any, Self

import pycanha_core as pcc

from pycanha.gmm import GeometryModel
from pycanha.io.results import load_results, save_results
from pycanha.tmm.thermalmathematicalmodel import ThermalMathematicalModel

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


class ThermalModel(pcc.tmm.ThermalModel):
    def __init__(
        self,
        name: str = "",
        tmm: ThermalMathematicalModel | None = None,
        gmm: GeometryModel | None = None,
    ) -> None:
        if (tmm is None) != (gmm is None):
            msg = "tmm and gmm must be provided together"
            raise ValueError(msg)

        if tmm is None:
            tmm = ThermalMathematicalModel(name)
            gmm = GeometryModel(name)
        elif gmm is None:
            msg = "tmm and gmm must be provided together"
            raise ValueError(msg)

        super().__init__(name, tmm, gmm)

        self._tmm = tmm
        self._gmm = gmm
        tmm._set_root_model(self)

    # The compiled base declares these as returning the pycanha-core classes.
    # Return the objects handed to the base constructor instead, so a caller
    # always gets the pycanha subclass, by construction rather than by
    # convention. The base getter returns these same objects today; going
    # through the stored reference is what keeps that guaranteed.
    @property
    def tmm(self) -> ThermalMathematicalModel:
        return self._tmm

    @property
    def gmm(self) -> GeometryModel:
        return self._gmm

    def build_tmm_from_gmm(
        self, options: pcc.conduction.TmmBuildOptions | None = None
    ) -> pcc.conduction.TmmBuildReport:
        """Populate the tmm from the gmm and what it holds beside its scene.

        See :func:`pycanha.conduction.build_tmm_from_gmm`.
        """
        conduction = import_module("pycanha_core").conduction
        chosen = conduction.TmmBuildOptions() if options is None else options
        report: pcc.conduction.TmmBuildReport = conduction.build_tmm_from_gmm(self, chosen)
        return report

    def explore(
        self, *, groups: Mapping[str, str | int | Sequence[int | str]] | None = None
    ) -> Any:
        """Open the interactive viewer on this model and block until it closes.

        The primary entry point of :mod:`pycanha.plot`: the geometry comes from
        :attr:`gmm` and the results panel from :attr:`tmm`, so this form is the
        one that can show both. ``groups`` names the groups of nodes between which
        the viewer draws the heat, as :func:`pycanha.flows.evaluate` takes them; by
        default, the parts of the model. Returns the window. See
        :func:`pycanha.plot.explore`.
        """
        # Imported on use, so a headless script that never opens a window does
        # not pay for the Qt widgets.
        return import_module("pycanha.plot.window").explore(self, groups=groups)

    def read_tmd(
        self,
        filepath: str,
        verbose: bool = False,
        **kwargs: object,
    ) -> None:
        self.tmm.read_tmd(filepath, verbose=verbose, **kwargs)

    def load_tmd(
        self,
        filepath: str,
        *,
        engine: str = "python",
        verbose: bool = False,
    ) -> Self:
        self.read_tmd(filepath, engine=engine, verbose=verbose)
        return self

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

    def save_results(
        self,
        filepath: str | Path,
        *,
        models: Sequence[str] | None = None,
        state: bool = True,
        compression: str | int | None = None,
    ) -> list[str]:
        """Write the results of this model to an HDF5 file.

        The data models in ``tmm.thermal_data.models`` (what the transient
        solvers wrote) and the temperature of every node (the result of a
        steady-state run). Returns the names of the data models written. See
        :func:`pycanha.io.save_results`.
        """
        return save_results(self, filepath, models=models, state=state, compression=compression)

    def load_results(
        self,
        filepath: str | Path,
        *,
        models: Sequence[str] | None = None,
        state: bool = True,
        overwrite: bool = False,
    ) -> list[str]:
        """Read results written by :meth:`save_results` back into this model.

        Returns the names of the data models read. See
        :func:`pycanha.io.load_results`.
        """
        return load_results(self, filepath, models=models, state=state, overwrite=overwrite)
