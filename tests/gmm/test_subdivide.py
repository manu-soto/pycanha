"""Single-node items cut into finer faces on the same node."""

import numpy as np
import pytest

from pycanha import gmm


def _item(name, start, cuts1=(0.0, 1.0), step=0):
    mesh = gmm.ThermalMesh(list(cuts1), [0.0, 1.0])
    mesh.node1_start = start
    mesh.node2_start = start + 1
    mesh.node1_step = step
    mesh.node2_step = step
    return gmm.GeometryItem(name, gmm.Rectangle((0, 0, 0), (1.2, 0, 0), (0, 1, 0)), mesh)


def _model(*items):
    model = gmm.GeometryModel("m")
    for item in items:
        model.add(item)
    return model


def _area_of(model, node):
    """Summed triangle area of the faces of a node (side-1 ids carry the triangles)."""
    mesh = model.mesh
    tri = np.asarray(mesh.triangles).astype(np.int64)
    pts = np.asarray(mesh.vertices, dtype=float)
    ids = np.asarray(mesh.face_ids).astype(np.int64)
    area = 0.5 * np.linalg.norm(
        np.cross(pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]]), axis=1
    )
    faces = set(model.faces_of_node(node))
    return float(sum(a for a, f in zip(area, ids, strict=True) if f in faces or f + 1 in faces))


def test_a_single_node_item_is_cut_on_its_node():
    model = _model(_item("panel", 100))
    assert len(model.faces_of_node(100)) == 1
    assert model.subdivide_single_node_items(4) == ["panel"]
    assert len(model.faces_of_node(100)) == 16
    assert len(model.faces_of_node(101)) == 16
    assert _area_of(model, 100) == pytest.approx(1.2)
    assert len(np.asarray(model.material_table().face_material)) == 32


def test_the_cuts_an_item_had_stay():
    model = _model(_item("strip", 200, cuts1=(0.0, 0.3, 1.0), step=0))
    model.subdivide_single_node_items(2)
    mesh = model.get_item("strip").thermal_mesh
    np.testing.assert_allclose(list(mesh.dir1_mesh), [0.0, 0.15, 0.3, 0.65, 1.0])
    np.testing.assert_allclose(list(mesh.dir2_mesh), [0.0, 0.5, 1.0])
    assert len(model.faces_of_node(200)) == 8


def test_items_with_several_nodes_are_left_or_refused():
    model = _model(_item("panel", 100), _item("meshed", 300, cuts1=(0.0, 0.5, 1.0), step=2))
    assert model.subdivide_single_node_items(3) == ["panel"]
    assert len(model.faces_of_node(300)) == 1
    with pytest.raises(ValueError, match="more than one node"):
        model.subdivide_single_node_items(3, items=["meshed"])
    with pytest.raises(ValueError, match="no geometry item"):
        model.subdivide_single_node_items(3, items=["absent"])


def test_subdivide_checks_its_input():
    mesh = gmm.ThermalMesh([0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="at least 1"):
        gmm.subdivide(mesh, 0)
    assert list(gmm.subdivide(mesh, 1).dir1_mesh) == [0.0, 1.0]
    two_nodes = gmm.ThermalMesh([0.0, 0.5, 1.0], [0.0, 1.0])
    two_nodes.node1_step = 1
    assert not gmm.is_single_node(two_nodes)
    with pytest.raises(ValueError, match="one node per side"):
        gmm.subdivide(two_nodes, 2)
