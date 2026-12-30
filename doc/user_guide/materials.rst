The library of materials
========================

:mod:`pycanha.materials` has the properties of common spacecraft materials, each
with the public document it comes from. :data:`~pycanha.materials.BULKS` holds
densities, conductivities and specific heats;
:data:`~pycanha.materials.FINISHES` solar absorptances and infrared emittances,
new and after an exposure in orbit.

.. code-block:: python

   from pycanha import materials

   print(materials.FINISHES["s13gp_lo1"])

.. code-block:: text

   White paint S13GP:6N/LO-1, zinc oxide in silicone
       absorptance 0.18, emittance 0.90 (not stated) [NASA/TP-2013-217498, table 15, p. 19]
       leo_ram: absorptance 0.18 -> 0.20, emittance 0.90 -> 0.89 after 3.95 years ...
       leo_wake: absorptance 0.18 -> 0.34, emittance 0.90 -> 0.90 after 3.95 years ...

Printing ``materials.BULKS`` or ``materials.FINISHES`` lists everything there
is; :doc:`/auto_examples/plot_materials` shows both lists.

Materials of a geometry
-----------------------

``material()`` gives the object a thermal mesh takes:

.. code-block:: python

   paint = materials.FINISHES["s13gp_lo1"]
   mesh.side1_optical = paint.material()               # beginning of life
   mesh.side1_optical = paint.material("leo_wake")     # after the exposure

   alloy = materials.BULKS["aluminium_6061_t6"]
   mesh.side1_material = alloy.material(293.15)        # its properties at 293.15 K

A hot case usually takes the finishes after an exposure like that of the
mission, and a cold case the new ones.

Properties that follow the temperature
--------------------------------------

Where the source gives a curve, the conduction build can follow it. Give the
parameters of the model, which receive the tables ``k_<name>`` and
``cp_<name>``:

.. code-block:: python

   mesh.side1_material = alloy.material(293.15, parameters=tm.parameters)

   options = pc.conduction.TmmBuildOptions()
   options.initial_temperature = 293.15
   tm.build_tmm_from_gmm(options)

Until a solve runs, the couplings and capacities are those at
``initial_temperature``, 0 K unless it is set. A transient with a specific heat
that changes needs ``CapacityScheme.AVERAGE_CAPACITY`` to keep the energy.

Beyond the ends of a table its last value holds, and the solver warns. Most
curves end at 300 K. ``steel_304l`` and ``steel_316l`` begin there, from another
source, whose conductivity at 300 K is about 15 and 9 % lower.

What to know about the values
-----------------------------

* They are the numbers the sources print; only the units change. A property
  without a public source is missing, and has to be given:
  ``materials.BULKS["g10_cr_warp"].material(density=...)`` and
  ``materials.FINISHES["osr"].material("geo_10_years", emissivity_ir=...)``.
* They are of the samples that were measured. A project uses the values of its
  own batches when it has them.
* The value before an exposure is the control its source compares with, and may
  differ from the beginning of life of the library. An emittance that was not
  measured after an exposure stays as it was when new. In the exposures outside
  the space station, a change of 0.01 is not significant.
* Contamination can matter more than time in geostationary orbit. The reflectors
  went from 0.08 to 0.10 in ten years on a clean satellite, and from 0.15 to 0.26
  in 337 days on another. ``geo_337_days_contaminated`` is the second one.
* Most emittances are normal ones, or their source does not say, while the
  radiative calculation takes hemispherical ones. ``Finish.emittance`` says which
  it is. They differ by a few hundredths in paints and films, and the
  hemispherical one is up to a third higher in bare metals.
