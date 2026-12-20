:mod:`pycanha.conduction` — Conduction from geometry
====================================================

.. currentmodule:: pycanha.conduction

Builds the conductive network of a TMM from the GMM. It creates one node per
face that carries a node number on a side either active-side selector picks,
and the in-plane and through-thickness couplings the *conductively* active ones
imply. See :doc:`/user_guide/conduction` for the split between the two.

Radiative couplings, parameters, formulas and thermal data are left untouched.
The build refuses to run on a TMM that already holds nodes or conductive
couplings.

.. code-block:: python

   import pycanha as pc

   model = pc.ThermalModel()
   ...                                    # build the geometry, number the faces
   report = model.build_tmm_from_gmm()
   print(pc.conduction.summary(report))

:func:`pycanha.conduction.build_tmm_from_gmm`, the same build as
:meth:`pycanha.ThermalModel.build_tmm_from_gmm`, is the core's build. It also
adds what the geometry model holds beside its shapes, each as one network part
more: its nodes without geometry (:class:`pycanha.gmm.NonGeometricNode`), the
volume nodes and conductors of its lumped solids (:class:`pycanha.gmm.LumpedSolid`),
the conductors of its fused edge interfaces (:class:`pycanha.gmm.EdgeInterface`),
and its tables against temperature, which go to the tmm's parameters. What a
face pair gets through its thickness is its shell's
``ThermalMesh.through_thickness`` (:class:`pycanha.gmm.ThroughThickness`):
by default the two half-slabs when both sides conduct, with ``BULK`` also when
a side only radiates, with ``EFFECTIVE`` a conductor and a radiative conductor
per unit area, with ``NONE`` nothing.

The builder is re-exported from :mod:`pycanha_core.conduction` unchanged:

* :class:`~pycanha_core.conduction.TmmBuildOptions`, what to generate and the
  conductance below which a coupling is dropped
* :func:`~pycanha_core.conduction.build_network_part`,
  :class:`~pycanha_core.conduction.NetworkPart` and
  :func:`~pycanha_core.conduction.commit_network_parts`, the two steps of that
  build, one item at a time
* :func:`~pycanha_core.conduction.assign_node_areas`, the node area ``a`` from
  the triangulation, which the build does not set
* :class:`~pycanha_core.conduction.TmmBuildReport`,
  :class:`~pycanha_core.conduction.BuildDiagnostic`,
  :class:`~pycanha_core.conduction.DiagnosticCode` and
  :func:`~pycanha_core.conduction.diagnostic_code_name`, what the build
  produced and what it had to skip or approximate
* :func:`~pycanha_core.conduction.intra_primitive_links`,
  :func:`~pycanha_core.conduction.for_each_intra_primitive_link`,
  :class:`~pycanha_core.conduction.FacePairLink` and
  :func:`~pycanha_core.conduction.through_thickness_conductance`, the same
  conductances one item at a time, without a model
* :func:`~pycanha_core.conduction.profile_of` and
  :class:`~pycanha_core.conduction.MeridianProfile`, the parametrisation each
  primitive's conductances are integrated over
* :func:`~pycanha_core.conduction.model_parts`,
  :func:`~pycanha_core.conduction.non_geometric_part`,
  :func:`~pycanha_core.conduction.lumped_solid_part`,
  :func:`~pycanha_core.conduction.lumped_solid_links` /
  :class:`~pycanha_core.conduction.SolidLink`,
  :func:`~pycanha_core.conduction.boundary_edge_cells` /
  :class:`~pycanha_core.conduction.EdgeCell` and
  :func:`~pycanha_core.conduction.sector_arc_conductance`, the parts the model
  adds beside its items and the factors behind them
* :func:`~pycanha_core.conduction.through_thickness_radiative`, the radiative
  conductor of an ``EFFECTIVE`` face pair

Reading a build report
----------------------

These render the build report in the same form the file readers produce, so
code that branches on :class:`~pycanha.io.diagnostics.Diagnostic` works for
both.

.. autofunction:: diagnostics

.. autofunction:: summary
