"""Conduction subpackage - building a tmm's conductive network from the gmm.

Re-exports the compiled ``pycanha_core.conduction`` builder so user code never
has to import ``pycanha_core`` directly::

    import pycanha as pc

    model = pc.ThermalModel()
    ...                                    # build the gmm, number the faces
    report = model.build_tmm_from_gmm()
    print(pc.conduction.summary(report))

The builder walks the geometry model and, for every active face that carries a
node number, creates one thermal node plus the in-plane and through-thickness
conductors those faces imply.  Whether a side conducts is
``ThermalMesh.conductive_active_side``, which is independent of the radiative
one: a surface can conduct without radiating and the other way round; what a
face pair gets through its thickness is ``ThermalMesh.through_thickness``
(:class:`~pycanha.gmm.ThroughThickness`).

Every geometry item builds its own :class:`NetworkPart` from its definition --
exact capacities, never a triangulation unless the item is cut -- and the parts
are written with the bulk calls.  :func:`build_network_part` and
:func:`commit_network_parts` expose the two steps.  What the geometry model
holds beside its scene -- nodes without geometry, lumped solids, fused edge
interfaces (:func:`model_parts`) and tables against temperature -- joins the
network in the same build.  The node area ``a`` is the triangulated one and is
not set by the build: call :func:`assign_node_areas` when it is needed.

Parameters and thermal data are left untouched, and so are the radiative couplings
but for the radiative conductors of ``ThroughThickness.EFFECTIVE``.  On a tmm that
already holds nodes or conductive couplings the build keeps the values that the user
or a file set.

The builder types are re-exported verbatim (the bindings are a 1:1, policy-free
exposure of the C++ core).  :func:`diagnostics` and :func:`summary` are added on
top so a report reads in the same vocabulary as the file readers'
:class:`pycanha.io.diagnostics.Diagnostic`, which is where most callers have
already met the idea of "converted, but here is what it cost".
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from pycanha.io.diagnostics import Diagnostic, DiagnosticCollector, Severity

if TYPE_CHECKING:
    from pycanha_core.conduction import (
        BuildDiagnostic,
        BulkLaw,
        BulkShares,
        BulkTables,
        ConductivityMean,
        DiagnosticCode,
        EdgeCell,
        FacePairLink,
        MeridianProfile,
        NetworkPart,
        SolidLink,
        TmmBuildOptions,
        TmmBuildReport,
        assign_node_areas,
        boundary_edge_cells,
        build_network_part,
        build_tmm_from_gmm,
        cell_far_field,
        commit_network_parts,
        diagnostic_code_name,
        for_each_intra_primitive_link,
        intra_primitive_links,
        lumped_solid_links,
        lumped_solid_part,
        model_parts,
        non_geometric_part,
        profile_of,
        sector_arc_conductance,
        through_thickness_conductance,
        through_thickness_radiative,
    )

__all__ = [
    "BuildDiagnostic",
    "BulkLaw",
    "BulkShares",
    "BulkTables",
    "ConductivityMean",
    "DiagnosticCode",
    "EdgeCell",
    "FacePairLink",
    "MeridianProfile",
    "NetworkPart",
    "SolidLink",
    "TmmBuildOptions",
    "TmmBuildReport",
    "assign_node_areas",
    "boundary_edge_cells",
    "build_network_part",
    "build_tmm_from_gmm",
    "cell_far_field",
    "commit_network_parts",
    "diagnostic_code_name",
    "diagnostics",
    "for_each_intra_primitive_link",
    "intra_primitive_links",
    "lumped_solid_links",
    "lumped_solid_part",
    "model_parts",
    "non_geometric_part",
    "profile_of",
    "sector_arc_conductance",
    "summary",
    "through_thickness_conductance",
    "through_thickness_radiative",
]

# Builder types and functions re-exported verbatim from the compiled
# pycanha_core.conduction module: build_tmm_from_gmm is the core's own, which
# builds the whole network.
_CORE_CONDUCTION_EXPORTS = frozenset(__all__) - {"diagnostics", "summary"}


#: How seriously to take each builder diagnostic.
#:
#: A build never fails on a diagnostic, so the severity says how much of the
#: model it costs.  ``INFO`` is a deliberate choice of the model's or of the
#: builder's -- an inactive side, a cutter-only primitive, the near-axis
#: conductance form.  ``WARNING`` is a conductively active side that ends up
#: contributing less than it asked to, including the in-plane conductors a cut
#: removes and the nodes it leaves uncoupled, and an edge interface that joins
#: less than it names.
_SEVERITIES: dict[str, Severity] = {
    "CutFacePairs": Severity.WARNING,
    "UncoupledNodes": Severity.WARNING,
    "UnmeshedPrimitive": Severity.INFO,
    "InactiveSideSkipped": Severity.INFO,
    "DiscreteLinkFallback": Severity.INFO,
    "AxisSingularity": Severity.INFO,
    "MissingBulk": Severity.WARNING,
    "ZeroThickness": Severity.WARNING,
    "ZeroConductivity": Severity.WARNING,
    "MixedBulkOnNode": Severity.WARNING,
    "NoNodeNumbers": Severity.WARNING,
    "DegenerateFacePair": Severity.WARNING,
    # A conductance or capacity that should follow a bulk table keeps its
    # value at the initial temperature.
    "TableFormulaSkipped": Severity.WARNING,
    "PartialEdgeInterface": Severity.WARNING,
    "UnjoinedInterface": Severity.WARNING,
}


def diagnostics(report: TmmBuildReport) -> list[Diagnostic]:
    """A build report's diagnostics in the form the file readers produce.

    The code is the core's name for the :class:`DiagnosticCode`, such as
    ``MissingBulk`` for ``MISSING_BULK``, written the way the reader codes are,
    and the geometry the builder was working on becomes the diagnostic's
    ``source``.
    """
    core = import_module("pycanha_core").conduction
    return [
        Diagnostic(
            severity=_SEVERITIES.get(core.diagnostic_code_name(item.code), Severity.WARNING),
            code=core.diagnostic_code_name(item.code),
            message=item.message,
            source=item.geometry_name,
        )
        for item in report.diagnostics
    ]


def summary(report: TmmBuildReport) -> str:
    """A short report of what the build produced and what it cost.

    Grouped by code with counts: a model that hits the same approximation on
    every primitive should read as one line, not as thousands of identical
    ones.  A build that cut geometry adds a line with what the cuts did to the
    network, and one that added what the model holds beside its scene a line
    with that.
    """
    counted = DiagnosticCollector(on_diagnostic=lambda _: None)
    for item in diagnostics(report):
        counted.add(item.severity, item.code, item.message, source=item.source)
    cuts = ""
    if report.face_pairs_cut or report.face_pairs_removed:
        cuts = (
            f"cuts: {report.face_pairs_cut} face pairs cut, "
            f"{report.face_pairs_removed} removed, "
            f"{report.links_trimmed} in-plane conductors kept over what is left, "
            f"{report.links_removed} removed\n"
        )
    beside = ""
    if report.non_geometric_nodes or report.volume_nodes or report.interface_conductors:
        beside = (
            f"beside the scene: {report.non_geometric_nodes} nodes without geometry, "
            f"{report.volume_nodes} volume nodes, "
            f"{report.interface_conductors} interface conductors\n"
        )
    return (
        f"{report.nodes_created} nodes, {report.conductors_created} conductors "
        f"from {report.items_processed} items ({report.items_skipped} skipped)\n"
        f"{cuts}{beside}{counted.summary()}"
    )


def __getattr__(name: str) -> Any:
    # Resolved lazily so importing pycanha does not pull in the compiled
    # builder unless it is actually used.
    if name in _CORE_CONDUCTION_EXPORTS:
        value = getattr(import_module("pycanha_core").conduction, name)
        globals()[name] = value
        return value

    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
