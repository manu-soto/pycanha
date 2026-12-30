Radiation without a GPU
=======================

View factors, radiative exchange and solar loads are traced through Vulkan, or
through Metal on macOS. They need a device with hardware ray tracing: an NVIDIA
RTX, an AMD Radeon RX 6000 or later, an Intel Arc, an Apple M3 or later. The
rest of pycanha, the solvers included, does not use the GPU.

On Linux and Windows a machine without such a GPU can still trace, with
*lavapipe*, the Vulkan driver of Mesa that runs on the processor. pycanha needs
no option for it: it takes the device it finds.

.. code-block:: python

   from pycanha import radiative

   print(radiative.is_available())
   print([device.name for device in radiative.enumerate_devices()])

With lavapipe this prints ``True`` and a device named ``llvmpipe``.

Linux
-----

.. code-block:: bash

   sudo apt install mesa-vulkan-drivers                  # Debian, Ubuntu
   sudo dnf install mesa-vulkan-drivers vulkan-loader    # RHEL and the like

The Mesa of the distribution has to be recent enough to trace rays:

=====================================  ===========================
Traces                                 Does not
=====================================  ===========================
Ubuntu 24.04 and 26.04                 Ubuntu 22.04 (Mesa 23.2)
Debian 13                              Debian 12 (Mesa 22.3)
RHEL, Rocky and AlmaLinux 9 and 10     RHEL and the like 8 (23.1)
=====================================  ===========================

On one that does not, and on a cluster where nothing can be installed, run
pycanha inside a container of one that does.

If the machine also has a GPU without ray tracing, name the driver to use:

.. code-block:: bash

   export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json

The file is called ``lvp_icd.x86_64.json`` in some versions of Mesa.

Windows
-------

1. Download ``mesa3d-<version>-release-msvc.7z`` from
   `mesa-dist-win <https://github.com/pal1000/mesa-dist-win/releases>`_ and
   unpack it.
2. Set the environment variable ``VK_DRIVER_FILES`` to the full path of its
   ``x64\lvp_icd.x86_64.json``. Vulkan ignores the variable in a console opened
   as administrator.

Vulkan itself, ``vulkan-1.dll``, comes with any graphics driver. If it is
missing, install the *Vulkan Runtime* from
`LunarG <https://vulkan.lunarg.com/sdk/home#windows>`_.

macOS
-----

There is no driver of this kind for Metal. A Mac before the M3 does everything
except the radiation.

What to expect
--------------

The results are those of a GPU within the noise of the method, but slower: a
few million rays per second on four cores for a simple scene. That is enough
for a model of some thousands of faces and for automated tests.

This checks an installation against a known answer, the view factor between two
unit squares facing each other at a distance of one, 0.1998:

.. code-block:: python

   import numpy as np

   import pycanha as pc
   from pycanha import gmm, radiative

   tm = pc.ThermalModel("squares")
   squares = {
       "lower": ((0, 0, 0), (1, 0, 0), (0, 1, 0)),
       "upper": ((0, 0, 1), (0, 1, 1), (1, 0, 1)),
   }
   for number, (name, points) in enumerate(squares.items()):
       mesh = gmm.ThermalMesh()
       mesh.radiative_active_side = gmm.ActiveSide.SIDE1
       mesh.side1_optical = mesh.side2_optical = gmm.OpticalMaterial("black", 1.0, 1.0)
       mesh.node1_start = 100 * (number + 1)
       tm.gmm.add(gmm.GeometryItem(name, gmm.Rectangle(*points), mesh))
   tm.gmm.create_mesh()

   device = radiative.Device.create()
   scene = radiative.RadiativeScene(device, tm.gmm.mesh_parts(), tm.gmm.material_table())
   factors = radiative.VfAccumulator(scene)
   scene.accumulate_vf(factors, radiative.TraceSettings(rays_per_face=1_000_000, seed=1))

   # Areas are 1, so the area times the view factor is the view factor.
   vf = factors.result().vf
   print(np.round(vf[:, : scene.num_faces()].sum(), 3))  # 0.2
