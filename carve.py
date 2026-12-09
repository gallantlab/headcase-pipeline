"""Carve the headcase out of the headcase block without Blender.

This module does the same operations as the Blender script in `blender_code.py`,
using the mesh-boolean library `manifold3d`:

1. the aligned head model is closed (the opening left by the scanner at the neck is
   capped) and expanded along its normals;
2. head model and customizations are subtracted from the headcase block;
3. the result is cut with boxes into two or four parts, which are rotated so that
   they lie flat on the print bed.

Coordinate system of the headcase models (mm): x is left-right, y points towards the
top of the head, z points towards the face.
"""

import struct

import numpy as np

# Gap (mm) between the cutting boxes and the planes that separate the parts
GAP = 0.1

# For every part: center of the cutting box, and the transformation applied to the
# part before saving it. The transformation is `new = old @ matrix.T + offset`. These
# values reproduce what the Blender script does (rotation around the center of the
# cutting box, to lay the part on its cut face).
_LAY_DOWN = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])  # y' = z, z' = -y
_UPSIDE_DOWN = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])
_IDENTITY = np.eye(3)
PARTS = {
    4: dict(
        front_bottom=((0, -20, 100), _LAY_DOWN, (0, -120, 80)),
        back_bottom=((0, -20, -100), _LAY_DOWN, (0, 80, 80)),
        front_top=((0, 180, 100), _IDENTITY, (0, 0, 0)),
        back_top=((0, 180, -100), _UPSIDE_DOWN, (0, 360, -200)),
    ),
    2: dict(
        front=((0, 0, 200), _LAY_DOWN, (0, -200, 200)),
        back=((0, 0, -200), _LAY_DOWN, (0, 200, -200)),
    ),
}
BOX_RADIUS = {4: 100.0 - GAP, 2: 200.0 - GAP}


def read_stl(path):
    """Read a binary or ASCII STL file. Returns triangles with shape (n, 3, 3)."""
    from qc_report import read_stl as _read_stl

    return _read_stl(path)


def write_stl(path, vertices, faces):
    """Write a binary STL file."""
    tris = np.asarray(vertices, dtype=float)[np.asarray(faces)]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1, keepdims=True)
    dtype = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    records = np.zeros(len(tris), dtype=dtype)
    records["n"] = cross / np.maximum(norm, 1e-20)
    records["v"] = tris
    with open(path, "wb") as f:
        f.write(b"headcase-pipeline".ljust(80, b"\0"))
        f.write(struct.pack("<I", len(tris)))
        f.write(records.tobytes())


def weld(tris):
    """Merge identical vertices of a triangle soup.

    Returns vertices (n, 3) and faces (m, 3). Triangles that use the same vertex
    twice are removed.
    """
    tris = np.asarray(tris, dtype=float)
    vertices, index = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
    faces = index.reshape(-1, 3)
    ok = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 2] != faces[:, 0])
    )
    return vertices, faces[ok]


def boundary_edges(faces):
    """Directed edges (n, 2) that belong to only one triangle."""
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    return edges[counts[inverse.ravel()] == 1]


def cap_holes(vertices, faces):
    """Close the holes of a mesh, connecting each boundary loop to its center.

    The head models are open where the scan ends (at the neck or shoulders); a mesh
    needs to be closed to be used in a boolean operation.

    Returns the new vertices and faces, and the number of holes that were closed.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = boundary_edges(faces)
    if len(edges) == 0:
        return vertices, faces, 0
    n = len(vertices)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    loops = np.unique(labels[edges[:, 0]])
    new_vertices, new_faces = [vertices], [faces]
    for ii, loop in enumerate(loops):
        loop_edges = edges[labels[edges[:, 0]] == loop]
        center = vertices[np.unique(loop_edges)].mean(0)
        new_vertices.append(center[None])
        # the boundary edges are reversed, so that the new triangles have the same
        # orientation as the triangles on the other side of the edges
        new_faces.append(
            np.column_stack(
                [loop_edges[:, 1], loop_edges[:, 0], np.full(len(loop_edges), n + ii)]
            )
        )
    return np.vstack(new_vertices), np.vstack(new_faces), len(loops)


def vertex_normals(vertices, faces):
    """Unit normals of the vertices (average of the face normals, area weighted)."""
    tris = vertices[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals = np.zeros_like(vertices)
    for ii in range(3):
        np.add.at(normals, faces[:, ii], cross)
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(norm, 1e-20)


def _to_manifold(vertices, faces, description):
    import manifold3d

    manifold = manifold3d.Manifold(
        manifold3d.Mesh(
            vert_properties=np.ascontiguousarray(vertices, dtype=np.float32),
            tri_verts=np.ascontiguousarray(faces, dtype=np.uint32),
        )
    )
    if manifold.status() != manifold3d.Error.NoError:
        raise ValueError(
            "The {} is not a valid closed surface ({}).".format(
                description, manifold.status()
            )
        )
    if manifold.volume() <= 0:
        raise ValueError(
            "The {} has no volume (are its faces inside out?).".format(description)
        )
    return manifold


def _from_manifold(manifold):
    mesh = manifold.to_mesh()
    vertices = np.asarray(mesh.vert_properties, dtype=float)[:, :3]
    return vertices, np.asarray(mesh.tri_verts)


def _bodies(tris):
    """Split triangles into connected bodies (see qc_report.split_bodies)."""
    from qc_report import split_bodies

    return split_bodies(tris)


def head_manifold(scanfile, expand_head_model=0.1):
    """Load the aligned head model as a closed surface, expanded along its normals.

    Returns the manifold and the number of holes that were closed.
    """
    vertices, faces = weld(read_stl(scanfile))
    vertices, faces, n_holes = cap_holes(vertices, faces)
    if expand_head_model:
        vertices = vertices + expand_head_model * vertex_normals(vertices, faces)
    try:
        return _to_manifold(vertices, faces, "head model"), n_holes
    except ValueError as e:
        raise ValueError(
            "{} The head model must be a single surface without self-intersections; "
            "try cleaning it in MeshLab, or generate the headcase with "
            "`--backend blender`.".format(e)
        )


def carve_headcase(
    scanfile, casefile, customizations=None, expand_head_model=0.1, verbose=True
):
    """Subtract head model and customizations from the headcase block.

    Returns
    -------
    carved : manifold3d.Manifold
        The headcase in one piece, in the coordinate system of the headcase block.
    """
    head, n_holes = head_manifold(scanfile, expand_head_model)
    if verbose and n_holes:
        print("Closed {} opening(s) of the head model".format(n_holes))
    removed = head
    if customizations is not None:
        for body in _bodies(read_stl(customizations)):
            removed = removed + _to_manifold(*weld(body), "customizations file")
    case = _to_manifold(*weld(read_stl(casefile)), "headcase model")
    carved = case - removed
    if carved.is_empty():
        raise ValueError("Nothing is left of the headcase after removing the head.")
    if verbose:
        print(
            "Volume of the headcase: {:.0f} cm3 (block: {:.0f} cm3)".format(
                carved.volume() / 1000, case.volume() / 1000
            )
        )
    return carved


def split_headcase(carved, nparts=4):
    """Cut the headcase into parts, oriented for printing.

    Returns a dictionary name -> (vertices, faces).
    """
    import manifold3d

    radius = BOX_RADIUS[nparts]
    parts = {}
    for name, (center, matrix, offset) in PARTS[nparts].items():
        box = manifold3d.Manifold.cube([2 * radius] * 3, True).translate(center)
        vertices, faces = _from_manifold(carved ^ box)
        parts[name] = (vertices @ matrix.T + np.asarray(offset, dtype=float), faces)
    return parts


def generate_parts(
    scanfile,
    casefile,
    outdir,
    customizations=None,
    nparts=4,
    expand_head_model=0.1,
    verbose=True,
):
    """Generate the parts of the headcase and store them as STL files in `outdir`.

    The files have the same names and orientations as the ones generated by the
    Blender script.

    Returns
    -------
    paths : dict
        File name -> path of the generated parts.
    """
    import os

    carved = carve_headcase(
        scanfile, casefile, customizations, expand_head_model, verbose=verbose
    )
    paths = {}
    for name, (vertices, faces) in split_headcase(carved, nparts).items():
        if len(faces) == 0:
            raise ValueError("The part {} of the headcase is empty.".format(name))
        paths[name + ".stl"] = os.path.join(outdir, name + ".stl")
        write_stl(paths[name + ".stl"], vertices, faces)
    return paths
