Verification
============

These cases have a known answer: a published figure or an exact solution. They
are solved through the public API of pycanha, from the geometry where there is
one, and compared with that answer. Run them with

.. code-block:: bash

   python -m verification

from the root of the `repository <https://github.com/pycanha-project/pycanha>`_.
The radiative cases need a ray-tracing device and are skipped without one.

The cases
---------

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Case
     - Problem
     - Source of the answer
   * - ``conduction.nafems_t4``
     - Plate of 0.6 m by 1 m, hot below, with convection on two sides
     - NAFEMS test T4 [1]_ [2]_, and separation of variables
   * - ``conduction.nafems_t2``
     - Bar held at 1000 K at one end that radiates from the other to 300 K
     - NAFEMS test T2 [1]_, and the root of the heat balance of the end
   * - ``conduction.variable_conductivity``
     - Slab between 200 K and 400 K whose conductivity is linear in temperature
     - Kirchhoff's transform ([3]_, section 2.1)
   * - ``transient.nafems_t3``
     - Bar at 0 °C with one end at 100 sin(πt/40) °C
     - NAFEMS test T3 [1]_, and Duhamel's integral
   * - ``transient.radiative_cooling``
     - Isothermal mass that radiates to 0 K
     - Integral of dT/dt = -s T⁴ ([3]_, section 5.2)
   * - ``radiation.view_factors``
     - Rectangles with a common edge, coaxial discs, two spheres
     - Configurations C-14, C-41 and C-137 of Howell's catalog [4]_
   * - ``radiation.spherical_cavity``
     - Emission of a grey sphere through its opening, with every bounce
     - Sparrow and Jonsson [5]_
   * - ``radiation.v_groove``
     - Sunlight absorbed by a groove with mirror walls
     - Mulford et al. [6]_
   * - ``radiation.shield``
     - Shell of emissivity 0.05 between two concentric spheres
     - Exchange between grey concentric spheres ([3]_, section 10.4)
   * - ``orbit.sunlit_sphere``
     - White sphere in sunlight
     - Heat balance T⁴ = αS / (4εσ)
   * - ``orbit.eclipse_cycle``
     - Sphere in a low orbit, heated by the Sun and the planet, with eclipses
     - Integral of C dT/dt = Q - g T⁴ in sunlight and in shadow

How far a result may be from the answer
---------------------------------------

The tolerance is set before the case runs, and never by looking at the result:

* **Published figures**: half a unit of their last digit.
* **Exact networks** (``nafems_t2`` and ``variable_conductivity``, where the
  nodes have the exact temperatures at any size): 10\ :sup:`-6` K.
* **Meshes and time steps**: the change of the result in the last refinement,
  which halves the cells and the time step. The error must also fall as the
  method says: order 2, within 0.25.
* **Traced results**: four standard errors for the number of rays, plus the area
  that a curved surface loses to its flat triangles.

Results
-------

With pycanha-core 0.25 and a million rays per surface, the default:

.. csv-table::
   :file: verification_results.csv
   :header-rows: 1
   :widths: 24 30 14 14 9 9

The published figure is compared with the result extrapolated from the last two
refinements where there is a mesh. The catalog tabulates 0.0294 for the two
spheres; the reference is the integral behind that figure, which gives 0.02959.

.. [1] *The Standard NAFEMS Benchmarks*, TNSB Rev. 3, NAFEMS, 1990.
.. [2] A. D. Cameron, J. A. Casey and G. B. Simpson, *NAFEMS Benchmark Tests for
   Thermal Analysis (Summary)*, NAFEMS, 1986.
.. [3] J. H. Lienhard IV and J. H. Lienhard V, `A Heat Transfer Textbook
   <https://ahtt.mit.edu/>`_.
.. [4] J. R. Howell, `A Catalog of Radiation Heat Transfer Configuration Factors
   <https://thermalradiation.net/>`_.
.. [5] E. M. Sparrow and V. K. Jonsson, `Absorption and Emission Characteristics
   of Diffuse Spherical Enclosures <https://ntrs.nasa.gov/citations/19620002825>`_,
   NASA TN D-1289, 1962.
.. [6] R. B. Mulford, N. S. Collins, M. S. Farnsworth, M. R. Jones and
   B. D. Iverson, `Total hemispherical apparent radiative properties of the
   infinite V-groove with specular reflection
   <https://par.nsf.gov/servlets/purl/10084751>`_, *Int. J. Heat Mass Transfer*
   124, 168-176, 2018.
