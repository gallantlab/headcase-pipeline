"""Carve the headcase out of the headcase block without Blender.

This module does the same operations as the Blender script in `blender_code.py`,
using the mesh-boolean library `manifold3d`:

1. the aligned head model is expanded along its normals and closed (the opening left
   by the scanner at the neck is capped);
2. head model and customizations are subtracted from the headcase block;
3. the result is cut with boxes into two or four parts, which are rotated so that
   they lie flat on the print bed.

Coordinate system of the headcase models (mm): x is left-right, y points towards the
top of the head, z points towards the face.
"""

import functools
import operator
import struct

import numpy as np

# Gap (mm) between the cutting boxes and the planes that separate the parts
GAP = 0.1

# Disconnected fragments of a cut part smaller than this fraction of the part's
# largest connected body are removed as stray carving/slicing artifacts.
MIN_PART_COMPONENT_FRACTION = 0.05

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
    faces = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
    tris = np.asarray(vertices, dtype=float)[faces]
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


def _unique_f32_vertices(pts_f32):
    """Order-preserving exact 1D deduplication of finite float32 (n, 3) rows."""
    pts_f32 = np.ascontiguousarray(pts_f32, dtype=np.float32)
    if not np.all(np.isfinite(pts_f32)):
        return np.unique(pts_f32, axis=0, return_inverse=True)
    # Canonicalize -0.0 to +0.0 so bit patterns match IEEE float32 equality
    canon = pts_f32 + np.float32(0.0)
    u = canon.view(np.uint32)
    mask = np.where(
        u >= np.uint32(0x80000000), np.uint32(0xFFFFFFFF), np.uint32(0x80000000)
    )
    uo = (u ^ mask).astype(np.uint64)
    hi = (uo[:, 0] << np.uint64(16)) | (uo[:, 1] >> np.uint64(16))
    lo = ((uo[:, 1] & np.uint64(0xFFFF)) << np.uint64(32)) | uo[:, 2]
    key = hi.astype(np.float64) + 1j * lo.astype(np.float64)
    _, first_idx, index = np.unique(key, return_index=True, return_inverse=True)
    return canon[first_idx], index.ravel()


def weld(tris):
    """Merge identical vertices of a triangle soup.

    Returns vertices (n, 3) and faces (m, 3). Coordinates are quantized to float32 to
    match `manifold3d.Mesh`. Degenerate triangles (two vertices equal) and duplicate
    faces are removed; pairs of identical triangles with opposite orientation cancel
    each other out.
    """
    tris = np.asarray(tris, dtype=np.float32)
    if len(tris) == 0:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=int)
    vertices, index = _unique_f32_vertices(tris.reshape(-1, 3))
    vertices = vertices.astype(float)
    faces = index.reshape(-1, 3)
    ok = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 2] != faces[:, 0])
    )
    faces = faces[ok]
    if len(faces) == 0:
        return vertices, faces

    # Deduplicate faces sharing the same 3 vertices; opposite-winding pairs
    # (zero-volume back-to-back fins, as in stls/n32.stl) cancel out.
    sorted_faces = np.sort(faces, axis=1)
    if len(vertices) < (1 << 21):
        sf_u64 = sorted_faces.astype(np.uint64)
        fkeys = (sf_u64[:, 0] << np.uint64(42)) | (sf_u64[:, 1] << np.uint64(21)) | sf_u64[:, 2]
        order = np.argsort(fkeys)
        sf_sorted = fkeys[order]
        if not np.any(sf_sorted[1:] == sf_sorted[:-1]):
            return vertices, faces
        _, inverse, counts = np.unique(fkeys, return_inverse=True, return_counts=True)
    else:
        _, inverse, counts = np.unique(
            sorted_faces, axis=0, return_inverse=True, return_counts=True
        )
        if not np.any(counts > 1):
            return vertices, faces

    inverse = inverse.ravel()
    keep = counts[inverse] == 1
    extra = []
    for group in np.where(counts > 1)[0]:
        idx = np.where(inverse == group)[0]
        group_faces = faces[idx]
        pos = np.argmin(group_faces, axis=1)
        v1 = group_faces[np.arange(len(group_faces)), (pos + 1) % 3]
        v2 = group_faces[np.arange(len(group_faces)), (pos + 2) % 3]
        parity = np.where(v1 < v2, 1, -1)
        net = int(parity.sum())
        if net > 0:
            extra.append(group_faces[np.where(parity > 0)[0][0]])
        elif net < 0:
            extra.append(group_faces[np.where(parity < 0)[0][0]])
    kept = faces[keep]
    if extra:
        kept = np.vstack([kept, np.asarray(extra, dtype=faces.dtype)])
    return vertices, kept


def boundary_edges(faces):
    """Directed edges (n, 2) that belong to only one triangle."""
    faces = np.asarray(faces)
    if len(faces) == 0:
        return np.zeros((0, 2), dtype=int)
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    n_v = int(faces.max()) + 1
    lo = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
    hi = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
    _, inverse, counts = np.unique(
        lo * n_v + hi, return_inverse=True, return_counts=True
    )
    return edges[counts[inverse.ravel()] == 1]


def _boundary_loops(edges):
    """Decompose directed boundary edges (n, 2) into edge-disjoint simple cycles."""
    outgoing = {}
    for u, v in edges:
        outgoing.setdefault(int(u), []).append(int(v))
    loops = []
    for start in list(outgoing):
        while outgoing[start]:
            path = [start]
            seen = {start: 0}
            cur = start
            while outgoing.get(cur):
                nxt = outgoing[cur].pop()
                if nxt in seen:
                    cycle_verts = path[seen[nxt] :]
                    loops.append(
                        np.column_stack(
                            [cycle_verts, cycle_verts[1:] + [cycle_verts[0]]]
                        )
                    )
                    del path[seen[nxt] + 1 :]
                    seen = {v: i for i, v in enumerate(path)}
                    cur = path[-1]
                else:
                    seen[nxt] = len(path)
                    path.append(nxt)
                    cur = nxt
            if len(path) > 1:
                raise ValueError("The mesh has non-manifold boundary edges.")
    return loops


def cap_holes(vertices, faces):
    """Close the holes of a mesh, connecting each boundary loop to its center.

    The head models are open where the scan ends (at the neck or shoulders); a mesh
    needs to be closed to be used in a boolean operation.

    Returns the new vertices and faces, and the number of holes that were closed.
    """
    edges = boundary_edges(faces)
    if len(edges) == 0:
        return vertices, faces, 0
    n = len(vertices)
    loops = _boundary_loops(edges)
    new_vertices, new_faces = [vertices], [faces]
    for ii, loop_edges in enumerate(loops):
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
    n_verts = len(vertices)
    tris = vertices[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals = np.zeros((n_verts, 3), dtype=float)
    for ii in range(3):
        f_col = faces[:, ii]
        for jj in range(3):
            normals[:, jj] += np.bincount(f_col, weights=cross[:, jj], minlength=n_verts)
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(norm, 1e-20)


def _to_manifold(vertices, faces, description):
    import manifold3d

    if len(faces) == 0:
        raise ValueError("The {} is empty.".format(description))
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
            "The {} has non-positive volume (are its faces inside out?).".format(
                description
            )
        )
    return manifold


def _from_manifold(manifold):
    mesh = manifold.to_mesh()
    vertices = np.asarray(mesh.vert_properties, dtype=float)[:, :3]
    return vertices, np.asarray(mesh.tri_verts)


def _compact_submesh(vertices, sub_faces):
    """Compact `vertices` to only those referenced by `sub_faces` in O(V + F)."""
    used_mask = np.zeros(len(vertices), dtype=bool)
    used_mask[sub_faces.ravel()] = True
    remap = np.cumsum(used_mask, dtype=sub_faces.dtype) - 1
    return vertices[used_mask], remap[sub_faces]


def split_welded_bodies(vertices, faces):
    """Split welded (vertices, faces) into edge-connected bodies.

    Grouping by shared undirected edges (rather than shared vertices) keeps solids
    that touch only at a pinch vertex separate so they can be unioned cleanly.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(faces) == 0:
        return []
    n_faces = len(faces)
    raw_edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    n_v = max(len(vertices), int(faces.max()) + 1)
    lo = np.minimum(raw_edges[:, 0], raw_edges[:, 1]).astype(np.int64)
    hi = np.maximum(raw_edges[:, 0], raw_edges[:, 1]).astype(np.int64)
    _, edge_ids = np.unique(lo * n_v + hi, return_inverse=True)
    edge_ids = edge_ids.ravel()
    face_ids = np.repeat(np.arange(n_faces), 3)
    n_edges = int(edge_ids.max()) + 1
    inc = coo_matrix(
        (np.ones(len(face_ids), dtype=np.int8), (face_ids, edge_ids)),
        shape=(n_faces, n_edges),
    )
    n_comp, labels = connected_components(inc @ inc.T, directed=False)
    if n_comp == 1:
        return [_compact_submesh(vertices, faces)]
    bodies = []
    for label in range(n_comp):
        sub_faces = faces[labels == label]
        bodies.append(_compact_submesh(vertices, sub_faces))
    return bodies


def _mesh_volume(vertices, faces):
    tris = vertices[faces]
    return abs(float(np.sum(np.cross(tris[:, 0], tris[:, 1]) * tris[:, 2])) / 6.0)


def _mesh_area(vertices, faces):
    tris = vertices[faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return 0.5 * float(np.linalg.norm(cross, axis=1).sum())


def remove_stray_components(
    vertices, faces, min_fraction=MIN_PART_COMPONENT_FRACTION
):
    """Drop small disconnected components from a welded mesh.

    Components with zero surface area or whose enclosed volume (falling back to
    surface area for open meshes) is smaller than `min_fraction` of the largest
    component are removed. Returns `(new_vertices, new_faces, n_removed)`.
    """
    bodies = split_welded_bodies(vertices, faces)
    if len(bodies) <= 1:
        if len(bodies) == 1 and not (_mesh_area(*bodies[0]) > 0):
            return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=int), 1
        return vertices, faces, 0
    areas = [_mesh_area(bv, bf) for bv, bf in bodies]
    vols = [_mesh_volume(bv, bf) for bv, bf in bodies]
    max_vol = max(vols)
    metrics = vols if max_vol > 1e-6 else areas
    max_metric = max(metrics)
    if not (max_metric > 0):
        return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=int), len(bodies)
    kept = [
        (bv, bf)
        for (bv, bf), area, metric in zip(bodies, areas, metrics)
        if area > 0 and metric >= min_fraction * max_metric
    ]
    n_removed = len(bodies) - len(kept)
    if n_removed == 0:
        return vertices, faces, 0
    out_verts = []
    out_faces = []
    offset = 0
    for bv, bf in kept:
        out_verts.append(bv)
        out_faces.append(bf + offset)
        offset += len(bv)
    return np.vstack(out_verts), np.vstack(out_faces), n_removed


def clean_part_stl(path, min_fraction=MIN_PART_COMPONENT_FRACTION, verbose=True):
    """Weld a part STL and drop small stray disconnected pieces in place.

    Used after the Blender backend exports each part STL so detached islands (e.g.
    under the chin on smaller heads, stray template specks, or zero-area two-triangle
    flaps) are removed just as in the manifold backend.
    """
    import os

    tris = read_stl(path)
    if len(tris) == 0 or not np.all(np.isfinite(tris)):
        return 0
    vertices, faces = weld(tris)
    if len(faces) == 0:
        write_stl(path, vertices, faces)
        return 0
    cleaned_verts, cleaned_faces, n_removed = remove_stray_components(
        vertices, faces, min_fraction=min_fraction
    )
    if n_removed > 0 or len(cleaned_faces) != len(tris):
        write_stl(path, cleaned_verts, cleaned_faces)
    if verbose and n_removed > 0:
        print(
            "Removed {} stray disconnected piece(s) from {}".format(
                n_removed, os.path.basename(path)
            )
        )
    return n_removed


def _union_manifolds(manifolds):
    """Union a list of manifolds across manifold3d 2.x/3.x/4.x."""
    import manifold3d

    if len(manifolds) == 1:
        return manifolds[0]
    if hasattr(manifold3d.Manifold, "batch_boolean"):
        return manifold3d.Manifold.batch_boolean(manifolds, manifold3d.OpType.Add)
    return functools.reduce(operator.add, manifolds)


def head_manifold(scanfile, expand_head_model=0.1):
    """Load the aligned head model as a closed surface, expanded along its normals.

    Returns the manifold and the number of holes that were closed.
    """
    vertices, faces = weld(read_stl(scanfile))
    if expand_head_model:
        vertices = vertices + expand_head_model * vertex_normals(vertices, faces)
    vertices, faces, n_holes = cap_holes(vertices, faces)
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
    import manifold3d

    head, n_holes = head_manifold(scanfile, expand_head_model)
    if verbose and n_holes:
        print("Closed {} opening(s) of the head model".format(n_holes))
    to_remove = [head]
    if customizations is not None:
        c_verts, c_faces = weld(read_stl(customizations))
        if len(c_faces) == 0:
            raise ValueError("The customizations file is empty.")
        for b_verts, b_faces in split_welded_bodies(c_verts, c_faces):
            to_remove.append(_to_manifold(b_verts, b_faces, "customizations file"))
    case = _to_manifold(*weld(read_stl(casefile)), "headcase model")
    if hasattr(manifold3d.Manifold, "batch_boolean"):
        carved = manifold3d.Manifold.batch_boolean(
            [case] + to_remove, manifold3d.OpType.Subtract
        )
    else:
        carved = case - _union_manifolds(to_remove)
    if carved.is_empty():
        raise ValueError("Nothing is left of the headcase after removing the head.")
    # Keep only the main connected headcase shell: on smaller heads or slender necks,
    # subtracting the chin/throat and side neck cut-outs can leave a detached floating
    # wedge under the chin (and s64.stl has a tiny stray speck below the block).
    pieces = carved.decompose()
    if len(pieces) > 1:
        pieces.sort(key=lambda m: m.volume(), reverse=True)
        dropped_cm3 = sum(m.volume() for m in pieces[1:]) / 1000
        carved = pieces[0]
        if verbose and dropped_cm3 >= 0.01:
            print(
                "Removed {} disconnected piece(s) from the headcase ({:.2f} cm3)".format(
                    len(pieces) - 1, dropped_cm3
                )
            )
    if verbose:
        print(
            "Volume of the headcase: {:.0f} cm3 (block: {:.0f} cm3)".format(
                carved.volume() / 1000, case.volume() / 1000
            )
        )
    return carved


def _drop_small_components(manifold, min_fraction=MIN_PART_COMPONENT_FRACTION):
    pieces = manifold.decompose()
    if len(pieces) <= 1:
        return manifold
    vols = [m.volume() for m in pieces]
    max_vol = max(vols)
    if max_vol <= 0:
        return manifold
    kept = [m for m, v in zip(pieces, vols) if v > 0 and v >= min_fraction * max_vol]
    if len(kept) == len(pieces):
        return manifold
    return _union_manifolds(kept)


def split_headcase(carved, nparts=4):
    """Cut the headcase into parts, oriented for printing.

    Returns a dictionary name -> (vertices, faces).
    """
    import manifold3d

    if nparts not in PARTS:
        raise ValueError("nparts must be 2 or 4, not {!r}".format(nparts))
    radius = BOX_RADIUS[nparts]
    parts = {}
    for name, (center, matrix, offset) in PARTS[nparts].items():
        box = manifold3d.Manifold.cube([2 * radius] * 3, True).translate(center)
        part = _drop_small_components(carved ^ box)
        vertices, faces = _from_manifold(part)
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
