"""Geometric Mathematical Model subpackage.

Object-centric scene graph mirroring ``pycanha-core`` 0.18: primitives,
materials, thermal meshes, transformations, the scene tree
(``GeometryItem`` / ``GeometryGroup`` / ``GeometryGroupCutted``), the
``GeometryModel`` (incl. ``mesh_parts`` / ``material_table`` raytracer scene
assembly) and ``ops`` / ``mesh.ops`` operations.

Visualization lives in :mod:`pycanha.plot` - ``pycanha.plot.to_polydata``,
``pycanha.plot.plot``, the picking helpers and the interactive viewer. The
``GeometryModel.plot*`` methods are the convenient way in.

A thermal mesh states its activity once per calculation -- ``ActiveSide``
selectors for the radiative and the conductive model separately -- so a surface
can take part in one and not the other.  :func:`active_side`,
:func:`active_sides` and :func:`with_side` convert between a selector and the
pair of per-side flags that file formats tend to store.
"""

from __future__ import annotations

import pycanha_core as pcc

from . import mesh, ops
from .materials import BulkMaterial, Color, OpticalMaterial
from .model import GeometryModel
from .primitives import (
    Cone,
    Cube,
    Cylinder,
    Disc,
    Paraboloid,
    Quadrilateral,
    Rectangle,
    Sphere,
    Triangle,
    TriangularPrism,
)
from .scene import CutSense, Geometry, GeometryGroup, GeometryGroupCutted, GeometryItem
from .thermalmesh import (
    ActiveSide,
    ThermalMesh,
    active_side,
    active_sides,
    is_single_node,
    subdivide,
    with_side,
)
from .transformations import CoordinateTransformation
from .trimesh import TriMeshD, TriMeshF

# These add nothing on top of the pycanha-core versions, so they are
# re-exported rather than subclassed: an empty subclass would not match the
# objects the core hands back.
#: Meshing tolerances (chordal deviation).
MeshOptions = pcc.gmm.MeshOptions

#: Meshes a single primitive against a ThermalMesh into a TriMeshD.
UvMesher = pcc.gmm.UvMesher

is_closed_solid = pcc.gmm.is_closed_solid

#: Exact area and area-weighted centroid of one face pair.
FacePairGeometry = pcc.gmm.FacePairGeometry

#: The exact geometry of every face pair of a primitive under its thermal mesh,
#: from the primitive's definition rather than its triangulation.
FacePairGeometryEvaluator = pcc.gmm.FacePairGeometryEvaluator

face_pair_geometry = pcc.gmm.face_pair_geometry

# What a geometry model holds beside its scene tree, which the conduction build
# adds to the network (see pycanha.conduction): the core's own types.
#: A thermal node with no geometry (ESATAN's NON_GEOMETRIC_THERMAL_NODE).
NonGeometricNode = pcc.gmm.NonGeometricNode

#: A fused joint between two items along an edge they share.
EdgeInterface = pcc.gmm.EdgeInterface

#: A lumped-parameter box or solid cylinder cut into cells.
LumpedSolid = pcc.gmm.LumpedSolid

#: How a shell's two sides are joined through its thickness
#: (``ThermalMesh.through_thickness``).
ThroughThickness = pcc.gmm.ThroughThickness

__all__ = [
    "ActiveSide",
    "BulkMaterial",
    "Color",
    "Cone",
    "CoordinateTransformation",
    "Cube",
    "CutSense",
    "Cylinder",
    "Disc",
    "EdgeInterface",
    "FacePairGeometry",
    "FacePairGeometryEvaluator",
    "Geometry",
    "GeometryGroup",
    "GeometryGroupCutted",
    "GeometryItem",
    "GeometryModel",
    "LumpedSolid",
    "MeshOptions",
    "NonGeometricNode",
    "OpticalMaterial",
    "Paraboloid",
    "Quadrilateral",
    "Rectangle",
    "Sphere",
    "ThermalMesh",
    "ThroughThickness",
    "TriMeshD",
    "TriMeshF",
    "Triangle",
    "TriangularPrism",
    "UvMesher",
    "active_side",
    "active_sides",
    "face_pair_geometry",
    "is_closed_solid",
    "is_single_node",
    "mesh",
    "ops",
    "subdivide",
    "with_side",
]
