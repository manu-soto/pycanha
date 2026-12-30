:mod:`pycanha.materials` — Library of materials
===============================================

.. currentmodule:: pycanha.materials

The properties of spacecraft materials with their public sources. See
:doc:`/user_guide/materials`.

.. autodata:: BULKS
   :no-value:

.. autodata:: FINISHES
   :no-value:

.. autoclass:: Library

.. autoclass:: Source

Bulk materials
--------------

.. autoclass:: Bulk
   :members: material

.. autoclass:: Value
   :special-members: __call__

.. autoclass:: Curve
   :members: table
   :special-members: __call__

Finishes
--------

.. autoclass:: Finish
   :members: material

.. autoclass:: Exposure
