"""Quality-control report for a generated headcase.

The report is a single self-contained HTML file showing how the aligned head model
sits inside the headcase, together with some automatic checks (alignment score, head
size, head poking through the headcase, thin walls). It is meant to be looked at
*before* starting a 3D print.

Coordinate system of the headcase models (mm): x is left-right, y points towards the
top of the head, z points towards the face.
"""

import base64
import datetime
import gzip
import html
import io
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

# Colors
INK = "#191919"
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#c2c2c2"
CRITICAL = "#dc3c3d"
SEQUENTIAL = ["#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]

# Checks
MAX_WALL_SHOWN = 15.0  # mm, upper limit of the wall thickness color scale
MIN_WALL = 2.0  # mm, thinner walls behind the head are flagged
MIN_POKE_AREA = 100.0  # mm^2, smaller areas of head outside the headcase are ignored
BOTTOM_MARGIN = 40.0  # mm, ignore this much above the bottom (the neck exits there)
# Plausible ranges for an adult head measured with swim cap (mm). Values outside
# these ranges usually mean that the scan has the wrong scale or was badly cropped.
PLAUSIBLE = dict(circumference=(480, 660), breadth=(125, 185), length=(160, 230))
# Interactive 3D views: the models are simplified to at most this many triangles,
# to keep the size of the report small (about 1 MB per 100,000 triangles).
VIEWER_TRIANGLES = dict(
    head=60000, head_with_parts=20000, case=15000, customizations=5000, part=25000
)

# name -> (image right, image up, towards the viewer)
VIEWS = {
    "Front": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "Back": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "Side (+x)": ((0, 0, -1), (0, 1, 0), (1, 0, 0)),
    "Side (-x)": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
    "Top": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "Bottom": ((1, 0, 0), (0, 0, 1), (0, -1, 0)),
}


def read_stl(path):
    """Read a binary or ASCII STL file. Returns triangles with shape (n, 3, 3)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = int(np.frombuffer(data[80:84], dtype="<u4")[0])
        if len(data) == 84 + 50 * n:
            dtype = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            return np.frombuffer(data[84:], dtype=dtype)["v"].astype(float)
    number = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    text = data.decode("ascii", "ignore")
    verts = re.findall(
        r"vertex\s+" + r"\s+".join([number] * 3), text, flags=re.IGNORECASE
    )
    if len(verts) == 0:
        if re.match(r"^\s*solid\b", text, flags=re.IGNORECASE) and re.search(
            r"\bendsolid\b", text, flags=re.IGNORECASE
        ):
            return np.zeros((0, 3, 3))
        raise ValueError("Cannot read {} as an STL file".format(path))
    if len(verts) % 3:
        raise ValueError("Cannot read {} as an STL file".format(path))
    return np.array(verts, dtype=float).reshape(-1, 3, 3)


def triangle_normals_areas(tris):
    """Unit normals (n, 3) and areas (n,) of triangles."""
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    areas = norm / 2.0
    normals = cross / np.maximum(norm, 1e-12)[:, None]
    return normals, areas


def sample_surface(tris, n_samples, rng):
    """Sample points uniformly on a triangle mesh. Returns points and normals."""
    normals, areas = triangle_normals_areas(tris)
    area_sum = areas.sum()
    if not (area_sum > 0):
        raise ValueError("The mesh has no surface")
    index = rng.choice(len(tris), n_samples, p=areas / area_sum)
    uv = rng.random_sample((n_samples, 2))
    flip = uv.sum(1) > 1
    uv[flip] = 1 - uv[flip]

    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    points = np.empty((n_samples, 3), dtype=float)
    out_normals = np.empty((n_samples, 3), dtype=float)
    chunk = 250000
    for start in range(0, n_samples, chunk):
        end = min(start + chunk, n_samples)
        idx = index[start:end]
        points[start:end] = (
            v0[idx] + uv[start:end, :1] * e1[idx] + uv[start:end, 1:] * e2[idx]
        )
        out_normals[start:end] = normals[idx]
    return points, out_normals


class SignedDistance:
    """Approximate signed distance to a closed mesh (negative inside).

    The mesh is densely sampled; the distance is the distance to the closest sample,
    and the sign is given by the normals of the closest samples. Accuracy is about
    the spacing of the samples (less than 1 mm with the default settings).
    """

    def __init__(self, tris, rng, n_samples=400000):
        self.points, self.normals = sample_surface(tris, n_samples, rng)
        # Sliding-midpoint 1D hyperplane splits avoid flat CAD plane degeneracy
        # and compact-node 3D box traversal overhead while preserving exact distances
        self.tree = cKDTree(
            self.points, leafsize=64, balanced_tree=False, compact_nodes=False
        )

    def __call__(self, query, k=6):
        dist, index = self.tree.query(query, k=k, workers=-1)
        if k == 1:
            dist, index = dist[:, None], index[:, None]
        offset = query[:, None, :] - self.points[index]
        side = np.einsum("nkj,nkj->nk", offset, self.normals[index])
        # closest samples count more
        weight = 1.0 / np.maximum(dist, 1e-6) ** 2
        sign = np.where((side * weight).sum(1) < 0, -1.0, 1.0)
        return sign * dist[:, 0]


def _unique_rounded_vertices(pts, decimals=4):
    """Deduplicate finite (n, 3) points rounded to `decimals` via 1D packed keys."""
    rpts = pts.round(decimals)
    if len(rpts) == 0:
        return np.zeros((0, 3), dtype=float), np.zeros(0, dtype=np.int64)
    scale = 10.0**decimals
    q_float = np.rint(rpts * scale)
    if np.all(np.abs(q_float) < 1e9):
        q = q_float.astype(np.int64)
        q -= q.min(axis=0)
        if int(q.max()) < (1 << 31):
            uo = q.astype(np.uint64)
            hi = (uo[:, 0] << np.uint64(16)) | (uo[:, 1] >> np.uint64(16))
            lo = ((uo[:, 1] & np.uint64(0xFFFF)) << np.uint64(32)) | uo[:, 2]
            key = hi.astype(np.float64) + 1j * lo.astype(np.float64)
            _, first_idx, inverse = np.unique(
                key, return_index=True, return_inverse=True
            )
            return rpts[first_idx], inverse.ravel()
    verts, inverse = np.unique(rpts, axis=0, return_inverse=True)
    return verts, inverse.ravel()


def split_bodies(tris):
    """Split triangles (n, 3, 3) into connected bodies (triangles sharing vertices)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(tris) == 0:
        return []
    pts = np.asarray(tris, dtype=float).reshape(-1, 3)
    if np.all(np.isfinite(pts)):
        _, index = _unique_rounded_vertices(pts, decimals=4)
    else:
        _, index = np.unique(pts.round(4), axis=0, return_inverse=True)
    index = index.reshape(-1, 3)
    n = int(index.max()) + 1
    rows = np.concatenate([index[:, 0], index[:, 1]])
    cols = np.concatenate([index[:, 1], index[:, 2]])
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    tri_labels = labels[index[:, 0]]
    return [tris[tri_labels == label] for label in np.unique(tri_labels)]


def index_mesh(tris):
    """Shared vertices (m, 3) and faces (n, 3) of triangles (n, 3, 3).

    Triangles with non-finite coordinates or with repeated vertices are dropped.
    """
    tris = np.asarray(tris, dtype=float).reshape(-1, 3, 3)
    tris = tris[np.all(np.isfinite(tris.reshape(len(tris), 9)), axis=1)]
    if len(tris) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    verts, inverse = _unique_rounded_vertices(tris.reshape(-1, 3), decimals=4)
    faces = inverse.reshape(-1, 3).astype(np.int64)
    distinct = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    return verts, faces[distinct]


def _vertex_sums(faces, values, n_vertices):
    """Sum over the faces around each vertex of per-face values (n, k)."""
    out = np.zeros((n_vertices, values.shape[1]))
    for corner in range(3):
        for j in range(values.shape[1]):
            out[:, j] += np.bincount(faces[:, corner], values[:, j], n_vertices)
    return out


def _decimate_indexed(verts, faces, max_triangles):
    """Vectorized topology-preserving QEM batch edge collapse on indexed `(verts, faces)`."""
    if len(faces) <= max_triangles:
        return verts, faces

    verts = np.asarray(verts, dtype=np.float64).copy()
    faces = np.asarray(faces, dtype=np.int64).copy()
    n_verts = len(verts)

    # Unweighted plane quadrics (squared distance in mm^2 to each face plane) so
    # small cutout faces carry equal plane weight to large CAD walls.
    corners = verts[faces]
    normals, areas = triangle_normals_areas(corners)
    plane = np.concatenate(
        [normals, -(normals * corners[:, 0]).sum(1, keepdims=True)], axis=1
    )
    upper = np.triu_indices(4)
    valid = np.where(areas > 1e-10, 1.0, 0.0)
    face_quadrics = valid[:, None] * plane[:, upper[0]] * plane[:, upper[1]]
    quadrics = _vertex_sums(faces, face_quadrics, n_verts)

    # Perpendicular wall quadrics along open boundary edges to preserve boundaries
    e_raw0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    e_raw1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    e_key = np.minimum(e_raw0, e_raw1) * n_verts + np.maximum(e_raw0, e_raw1)
    _, first_idx, counts = np.unique(e_key, return_index=True, return_counts=True)
    bnd = counts == 1
    if np.any(bnd):
        bi = first_idx[bnd]
        b_u, b_v = e_raw0[bi], e_raw1[bi]
        e_face = bi % len(faces)
        bn = np.cross(normals[e_face], verts[b_v] - verts[b_u])
        blen = np.linalg.norm(bn, axis=1, keepdims=True)
        ok = blen[:, 0] > 1e-12
        if np.any(ok):
            b_u, b_v = b_u[ok], b_v[ok]
            bn = bn[ok] / blen[ok]
            bp = np.concatenate([bn, -(bn * verts[b_u]).sum(1, keepdims=True)], axis=1)
            bq = 10.0 * bp[:, upper[0]] * bp[:, upper[1]]
            for j in range(10):
                quadrics[:, j] += np.bincount(b_u, bq[:, j], n_verts)
                quadrics[:, j] += np.bincount(b_v, bq[:, j], n_verts)

    blocked_keys = np.empty(0, dtype=np.int64)
    for _ in range(200):
        n_faces = len(faces)
        if n_faces <= max_triangles:
            break

        if n_verts > max(n_faces, 1000):
            used_mask = np.zeros(n_verts, dtype=bool)
            used_mask[faces.ravel()] = True
            n_used = int(used_mask.sum())
            if n_used < 0.70 * n_verts:
                remap_c = np.cumsum(used_mask, dtype=np.int64) - 1
                if len(blocked_keys) > 0:
                    bu_old = blocked_keys // n_verts
                    bv_old = blocked_keys - bu_old * n_verts
                    keep_b = used_mask[bu_old] & used_mask[bv_old]
                    bu_new = remap_c[bu_old[keep_b]]
                    bv_new = remap_c[bv_old[keep_b]]
                    blocked_keys = np.unique(
                        np.minimum(bu_new, bv_new) * n_used
                        + np.maximum(bu_new, bv_new)
                    )
                verts = verts[used_mask]
                quadrics = quadrics[used_mask]
                faces = remap_c[faces]
                n_verts = n_used

        # Unique undirected edges via packed 1D keys
        e0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
        e1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
        lo = np.minimum(e0, e1)
        hi = np.maximum(e0, e1)
        keys, e_counts = np.unique(lo * n_verts + hi, return_counts=True)
        u = keys // n_verts
        v = keys - u * n_verts

        bnd_edge_mask = e_counts != 2
        is_bnd_vert = np.zeros(n_verts, dtype=bool)
        if np.any(bnd_edge_mask):
            is_bnd_vert[u[bnd_edge_mask]] = True
            is_bnd_vert[v[bnd_edge_mask]] = True

        eligible = (e_counts <= 2) & ~(
            (e_counts == 2) & is_bnd_vert[u] & is_bnd_vert[v]
        )
        if len(blocked_keys) > 0 and len(keys) > 0:
            pos = np.searchsorted(keys, blocked_keys)
            in_b = pos < len(keys)
            pos_v = pos[in_b]
            hit = pos_v[keys[pos_v] == blocked_keys[in_b]]
            eligible[hit] = False

        el_idx = np.flatnonzero(eligible)
        if len(el_idx) == 0:
            if len(blocked_keys) > 0:
                blocked_keys = np.empty(0, dtype=np.int64)
                continue
            break

        u_el = u[el_idx]
        v_el = v[el_idx]
        ec_el = e_counts[el_idx]

        # Optimal collapse point x* solving A x = -b (3x3 symmetric Cramer's rule)
        q_sum = quadrics[u_el] + quadrics[v_el]
        a00, a01, a02, b0 = q_sum[:, 0], q_sum[:, 1], q_sum[:, 2], q_sum[:, 3]
        a11, a12, b1 = q_sum[:, 4], q_sum[:, 5], q_sum[:, 6]
        a22, b2, c = q_sum[:, 7], q_sum[:, 8], q_sum[:, 9]

        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01
        det = a00 * c00 + a01 * c01 + a02 * c02

        trace = a00 + a11 + a22
        good_det = np.abs(det) > 1e-6 * np.maximum(trace**3, 1e-30)
        safe_det = np.where(good_det, det, 1.0)
        x_opt = np.column_stack(
            [
                -(c00 * b0 + c01 * b1 + c02 * b2) / safe_det,
                -(c01 * b0 + c11 * b1 + c12 * b2) / safe_det,
                -(c02 * b0 + c12 * b1 + c22 * b2) / safe_det,
            ]
        )

        vu, vv = verts[u_el], verts[v_el]
        vm = 0.5 * (vu + vv)
        edge_len_sq = np.einsum("ij,ij->i", vv - vu, vv - vu)
        d_opt = x_opt - vm
        too_far = np.einsum("ij,ij->i", d_opt, d_opt) > np.maximum(edge_len_sq, 1e-12)
        use_opt = good_det & ~too_far

        def _eval_q(p):
            px, py, pz = p[:, 0], p[:, 1], p[:, 2]
            return (
                a00 * px * px
                + a11 * py * py
                + a22 * pz * pz
                + 2.0 * (a01 * px * py + a02 * px * pz + a12 * py * pz)
                + 2.0 * (b0 * px + b1 * py + b2 * pz)
                + c
            )

        best_cost = _eval_q(vm)
        best_pos = vm.copy()
        for cand_p in (vu, vv):
            err_p = _eval_q(cand_p)
            better = err_p < best_cost
            if np.any(better):
                best_cost = np.where(better, err_p, best_cost)
                best_pos[better] = cand_p[better]
        if np.any(use_opt):
            err_opt = _eval_q(x_opt)
            better = use_opt & (err_opt <= best_cost)
            if np.any(better):
                best_cost = np.where(better, err_opt, best_cost)
                best_pos[better] = x_opt[better]

        best_cost = np.maximum(best_cost, 0.0)
        # Tiny length tie-breaker collapses shorter edges first on flat regions
        score = best_cost + 1e-8 * edge_len_sq

        target_collapses = max(1, (n_faces - max_triangles + 1) // 2)
        max_try = min(len(score), max(target_collapses * 3, 2000))
        if max_try < len(score):
            cand = np.argpartition(score, max_try - 1)[:max_try]
            cand = cand[np.argsort(score[cand])]
        else:
            cand = np.argsort(score)

        cu = u_el[cand]
        cv = v_el[cand]
        cpos = best_pos[cand]
        cec = ec_el[cand]
        m_cand = len(cand)

        # Multi-pass vectorized Luby distance-2 independent set + link & flip checks
        locked = np.zeros(n_verts, dtype=bool)
        alive = np.ones(m_cand, dtype=bool)
        acc_u, acc_v, acc_pos = [], [], []
        new_blocked = []
        n_acc = 0
        min_worthwhile = min(256, max(16, target_collapses // 16))

        for _pass in range(4):
            if n_acc >= target_collapses:
                break
            alive &= ~(locked[cu] | locked[cv])
            act = np.flatnonzero(alive)
            if len(act) == 0 or (_pass > 0 and n_acc > 0 and len(act) < min_worthwhile):
                break

            inf_rank = m_cand + 1
            v_min = np.full(n_verts, inf_rank, dtype=np.int64)
            np.minimum.at(v_min, cu[act], act)
            np.minimum.at(v_min, cv[act], act)

            nbr_min = v_min.copy()
            np.minimum.at(nbr_min, u, v_min[v])
            np.minimum.at(nbr_min, v, v_min[u])

            win = act[(act <= nbr_min[cu[act]]) & (act <= nbr_min[cv[act]])]
            if len(win) == 0 or (_pass > 0 and n_acc > 0 and len(win) < min_worthwhile):
                break
            alive[win] = False

            su_w = cu[win]
            sv_w = cv[win]
            spos_w = cpos[win]
            sec_w = cec[win]
            kw = len(win)

            # Link condition prevents creating non-manifold edges or pinching handles
            tag_a = np.full(n_verts, -1, dtype=np.int64)
            tag_b = np.full(n_verts, -1, dtype=np.int64)
            tag_a[su_w] = np.arange(kw, dtype=np.int64)
            tag_b[sv_w] = np.arange(kw, dtype=np.int64)

            ta_u, ta_v = tag_a[u], tag_a[v]
            ma1 = (ta_u >= 0) & (v != sv_w[np.maximum(ta_u, 0)])
            ma2 = (ta_v >= 0) & (u != sv_w[np.maximum(ta_v, 0)])
            pairs_a = np.concatenate(
                [ta_u[ma1] * n_verts + v[ma1], ta_v[ma2] * n_verts + u[ma2]]
            )

            tb_u, tb_v = tag_b[u], tag_b[v]
            mb1 = (tb_u >= 0) & (v != su_w[np.maximum(tb_u, 0)])
            mb2 = (tb_v >= 0) & (u != su_w[np.maximum(tb_v, 0)])
            pairs_b = np.concatenate(
                [tb_u[mb1] * n_verts + v[mb1], tb_v[mb2] * n_verts + u[mb2]]
            )

            all_pairs = np.sort(np.concatenate([pairs_a, pairs_b]))
            if len(all_pairs) > 1:
                dup = all_pairs[:-1] == all_pairs[1:]
                common_k = all_pairs[:-1][dup] // n_verts
                common_cnt = np.bincount(common_k, minlength=kw)
            else:
                common_cnt = np.zeros(kw, dtype=np.int64)

            link_ok = common_cnt == sec_w
            if not np.all(link_ok):
                bad_l = ~link_ok
                new_blocked.append(su_w[bad_l] * n_verts + sv_w[bad_l])
            if not np.any(link_ok):
                continue
            su_w = su_w[link_ok]
            sv_w = sv_w[link_ok]
            spos_w = spos_w[link_ok]
            kw = len(su_w)

            # Reject collapses that flip or severely fold any surviving incident face
            cid = np.full(n_verts, -1, dtype=np.int64)
            cid[su_w] = np.arange(kw, dtype=np.int64)
            cid[sv_w] = np.arange(kw, dtype=np.int64)
            fcid = cid[faces]
            surv = np.flatnonzero((fcid >= 0).sum(axis=1) == 1)
            if len(surv) > 0:
                surv_k = fcid[surv].max(axis=1)
                sf = faces[surv]
                old_c = verts[sf]
                old_n = np.cross(old_c[:, 1] - old_c[:, 0], old_c[:, 2] - old_c[:, 0])
                old_len = np.linalg.norm(old_n, axis=1)
                fn_ok = old_len > 1e-12

                c0 = np.where(
                    (fcid[surv, 0] >= 0)[:, None],
                    spos_w[np.maximum(fcid[surv, 0], 0)],
                    old_c[:, 0],
                )
                c1 = np.where(
                    (fcid[surv, 1] >= 0)[:, None],
                    spos_w[np.maximum(fcid[surv, 1], 0)],
                    old_c[:, 1],
                )
                c2 = np.where(
                    (fcid[surv, 2] >= 0)[:, None],
                    spos_w[np.maximum(fcid[surv, 2], 0)],
                    old_c[:, 2],
                )
                new_n = np.cross(c1 - c0, c2 - c0)
                new_n2 = np.einsum("ij,ij->i", new_n, new_n)
                with np.errstate(divide="ignore", invalid="ignore"):
                    old_unit = np.where(
                        fn_ok[:, None],
                        old_n / np.maximum(old_len[:, None], 1e-30),
                        0.0,
                    )
                dot = np.einsum("ij,ij->i", new_n, old_unit)
                bad_face = fn_ok & (
                    (new_n2 <= 1e-24) | (dot <= 0.0) | (dot * dot <= 0.04 * new_n2)
                )
                if np.any(bad_face):
                    bad_k = np.zeros(kw, dtype=bool)
                    bad_k[surv_k[bad_face]] = True
                    new_blocked.append(su_w[bad_k] * n_verts + sv_w[bad_k])
                    keep_k = ~bad_k
                    su_w = su_w[keep_k]
                    sv_w = sv_w[keep_k]
                    spos_w = spos_w[keep_k]
                    kw = len(su_w)

            if kw == 0:
                continue

            if n_acc + kw > target_collapses:
                take = target_collapses - n_acc
                su_w = su_w[:take]
                sv_w = sv_w[:take]
                spos_w = spos_w[:take]
                kw = take

            win_v = np.zeros(n_verts, dtype=bool)
            win_v[su_w] = True
            win_v[sv_w] = True
            locked |= win_v
            hit_e = win_v[u] | win_v[v]
            locked[u[hit_e]] = True
            locked[v[hit_e]] = True

            acc_u.append(su_w)
            acc_v.append(sv_w)
            acc_pos.append(spos_w)
            n_acc += kw

        if new_blocked:
            blocked_keys = np.unique(np.concatenate([blocked_keys] + new_blocked))

        if n_acc == 0:
            if new_blocked and n_faces > 12000:
                continue
            break

        if len(blocked_keys) > 0:
            bu_k = blocked_keys // n_verts
            bv_k = blocked_keys - bu_k * n_verts
            blocked_keys = blocked_keys[~(locked[bu_k] | locked[bv_k])]

        su = np.concatenate(acc_u)
        sv = np.concatenate(acc_v)
        verts[su] = np.vstack(acc_pos)
        quadrics[su] += quadrics[sv]
        remap = np.arange(n_verts, dtype=np.int64)
        remap[sv] = su
        faces = remap[faces]
        keep = (
            (faces[:, 0] != faces[:, 1])
            & (faces[:, 1] != faces[:, 2])
            & (faces[:, 0] != faces[:, 2])
        )
        faces = faces[keep]
        if len(faces) > max_triangles and len(faces) <= 12000 and n_acc < 32:
            break

    if len(faces) > max_triangles:
        verts, faces = _greedy_decimate_remainder(
            verts, faces, quadrics, max_triangles
        )
        return verts, faces

    used_mask = np.zeros(n_verts, dtype=bool)
    used_mask[faces.ravel()] = True
    remap_f = np.cumsum(used_mask, dtype=np.int64) - 1
    return verts[used_mask], remap_f[faces]


def _greedy_decimate_remainder(verts, faces, quadrics, max_triangles):
    """Greedy QEM edge-collapse finisher when vectorized batching stalls above target."""
    n_verts = len(verts)
    for _ in range(100):
        n_faces = len(faces)
        if n_faces <= max_triangles:
            break

        if n_verts > max(n_faces, 500):
            used_mask = np.zeros(n_verts, dtype=bool)
            used_mask[faces.ravel()] = True
            n_used = int(used_mask.sum())
            if n_used < 0.85 * n_verts:
                remap_c = np.cumsum(used_mask, dtype=np.int64) - 1
                verts = verts[used_mask]
                quadrics = quadrics[used_mask]
                faces = remap_c[faces]
                n_verts = n_used

        e0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
        e1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
        lo = np.minimum(e0, e1)
        hi = np.maximum(e0, e1)
        keys, e_counts = np.unique(lo * n_verts + hi, return_counts=True)
        u = keys // n_verts
        v = keys - u * n_verts

        q_sum = quadrics[u] + quadrics[v]
        a00, a01, a02, b0 = q_sum[:, 0], q_sum[:, 1], q_sum[:, 2], q_sum[:, 3]
        a11, a12, b1 = q_sum[:, 4], q_sum[:, 5], q_sum[:, 6]
        a22, b2, c = q_sum[:, 7], q_sum[:, 8], q_sum[:, 9]

        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01
        det = a00 * c00 + a01 * c01 + a02 * c02

        trace = a00 + a11 + a22
        good_det = np.abs(det) > 1e-6 * np.maximum(trace**3, 1e-30)
        safe_det = np.where(good_det, det, 1.0)
        x_opt = np.column_stack(
            [
                -(c00 * b0 + c01 * b1 + c02 * b2) / safe_det,
                -(c01 * b0 + c11 * b1 + c12 * b2) / safe_det,
                -(c02 * b0 + c12 * b1 + c22 * b2) / safe_det,
            ]
        )

        vu, vv = verts[u], verts[v]
        vm = 0.5 * (vu + vv)
        edge_len_sq = np.einsum("ij,ij->i", vv - vu, vv - vu)
        d_opt = x_opt - vm
        too_far = np.einsum("ij,ij->i", d_opt, d_opt) > np.maximum(edge_len_sq, 1e-12)
        use_opt = good_det & ~too_far

        def _eval_q(p):
            px, py, pz = p[:, 0], p[:, 1], p[:, 2]
            return (
                a00 * px * px
                + a11 * py * py
                + a22 * pz * pz
                + 2.0 * (a01 * px * py + a02 * px * pz + a12 * py * pz)
                + 2.0 * (b0 * px + b1 * py + b2 * pz)
                + c
            )

        best_cost = _eval_q(vm)
        best_pos = vm.copy()
        for cand_p in (vu, vv):
            err_p = _eval_q(cand_p)
            better = err_p < best_cost
            if np.any(better):
                best_cost = np.where(better, err_p, best_cost)
                best_pos[better] = cand_p[better]
        if np.any(use_opt):
            err_opt = _eval_q(x_opt)
            better = use_opt & (err_opt <= best_cost)
            if np.any(better):
                best_cost = np.where(better, err_opt, best_cost)
                best_pos[better] = x_opt[better]

        best_cost = np.maximum(best_cost, 0.0)
        score = np.where(e_counts > 2, np.inf, best_cost + 1e-8 * edge_len_sq)

        target_collapses = max(1, (n_faces - max_triangles + 1) // 2)

        f_verts = faces.reshape(-1)
        f_ids = np.repeat(np.arange(n_faces, dtype=np.int64), 3)
        v_order = np.argsort(f_verts, kind="mergesort")
        v_sorted = f_verts[v_order]
        f_sorted = f_ids[v_order].tolist()
        counts_v = np.bincount(v_sorted, minlength=n_verts)
        v_ends = np.cumsum(counts_v).tolist()
        v_starts = [0] + v_ends[:-1]

        fc = verts[faces]
        fn_raw = np.cross(fc[:, 1] - fc[:, 0], fc[:, 2] - fc[:, 0])
        fn_len = np.linalg.norm(fn_raw, axis=1)
        fn_unit = np.divide(
            fn_raw,
            fn_len[:, None],
            out=np.zeros_like(fn_raw),
            where=fn_len[:, None] > 1e-12,
        )

        bnd_edge_mask = e_counts != 2
        is_bnd_vert = np.zeros(n_verts, dtype=bool)
        if np.any(bnd_edge_mask):
            is_bnd_vert[u[bnd_edge_mask]] = True
            is_bnd_vert[v[bnd_edge_mask]] = True

        faces_list = faces.tolist()
        verts_list = verts.tolist()
        fn_list = fn_unit.tolist()
        fn_ok = (fn_len > 1e-12).tolist()
        bnd_v_list = is_bnd_vert.tolist()

        # Sweep top candidates first; if none can collapse, sweep all remaining edges
        selected_u, selected_v, selected_pos = [], [], []
        first_try = min(len(score), max(target_collapses * 6, 4000))
        try_limits = (
            [first_try, len(score)] if first_try < len(score) else [len(score)]
        )
        start_rank = 0
        cand_full = None
        locked = [False] * n_verts

        for limit in try_limits:
            if limit < len(score):
                sub = np.argpartition(score, limit - 1)[:limit]
                cand_slice = sub[np.argsort(score[sub])]
            else:
                if cand_full is None:
                    cand_full = np.argsort(score)
                cand_slice = cand_full[start_rank:]
            start_rank = limit

            for a, b, (px, py, pz), ec in zip(
                u[cand_slice].tolist(),
                v[cand_slice].tolist(),
                best_pos[cand_slice].tolist(),
                e_counts[cand_slice].tolist(),
            ):
                if len(selected_u) >= target_collapses or ec > 2:
                    break
                if locked[a] or locked[b]:
                    continue
                if ec == 2 and bnd_v_list[a] and bnd_v_list[b]:
                    continue

                fa = f_sorted[v_starts[a] : v_ends[a]]
                fb = f_sorted[v_starts[b] : v_ends[b]]

                na = set()
                for fi in fa:
                    t0, t1, t2 = faces_list[fi]
                    na.add(t0)
                    na.add(t1)
                    na.add(t2)
                na.discard(a)
                na.discard(b)
                nb = set()
                for fi in fb:
                    t0, t1, t2 = faces_list[fi]
                    nb.add(t0)
                    nb.add(t1)
                    nb.add(t2)
                nb.discard(a)
                nb.discard(b)
                if len(na & nb) != ec:
                    continue

                bad = False
                for src, flist, other in ((a, fa, b), (b, fb, a)):
                    for fi in flist:
                        t0, t1, t2 = faces_list[fi]
                        if t0 == other or t1 == other or t2 == other or not fn_ok[fi]:
                            continue
                        p0 = (px, py, pz) if t0 == src else verts_list[t0]
                        p1 = (px, py, pz) if t1 == src else verts_list[t1]
                        p2 = (px, py, pz) if t2 == src else verts_list[t2]
                        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                        vx_, vy_, vz_ = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                        nx = uy * vz_ - uz * vy_
                        ny = uz * vx_ - ux * vz_
                        nz = ux * vy_ - uy * vx_
                        n2 = nx * nx + ny * ny + nz * nz
                        if n2 <= 1e-24:
                            bad = True
                            break
                        ox, oy, oz = fn_list[fi]
                        dot = nx * ox + ny * oy + nz * oz
                        if dot <= 0.0 or dot * dot <= 0.04 * n2:
                            bad = True
                            break
                    if bad:
                        break
                if bad:
                    continue

                locked[a] = True
                locked[b] = True
                for wv in na:
                    locked[wv] = True
                for wv in nb:
                    locked[wv] = True
                selected_u.append(a)
                selected_v.append(b)
                selected_pos.append((px, py, pz))

            if selected_u:
                break

        if not selected_u:
            break

        su = np.array(selected_u, dtype=np.int64)
        sv = np.array(selected_v, dtype=np.int64)
        verts[su] = np.array(selected_pos, dtype=np.float64)
        quadrics[su] += quadrics[sv]
        remap = np.arange(n_verts, dtype=np.int64)
        remap[sv] = su
        faces = remap[faces]
        keep = (
            (faces[:, 0] != faces[:, 1])
            & (faces[:, 1] != faces[:, 2])
            & (faces[:, 0] != faces[:, 2])
        )
        faces = faces[keep]

    used_mask = np.zeros(n_verts, dtype=bool)
    used_mask[faces.ravel()] = True
    remap_f = np.cumsum(used_mask, dtype=np.int64) - 1
    return verts[used_mask], remap_f[faces]


def decimate(tris, max_triangles):
    """Simplify a triangle mesh (n, 3, 3) to at most `max_triangles` triangles.

    Uses topology-preserving quadric error metric (QEM) batch edge collapse
    (Garland & Heckbert, 1997): edges are ranked by the squared distance of their
    optimal collapse position to the planes of the adjacent triangles, and batches
    of independent low-error edges that keep manifold topology and face orientation
    are collapsed together. Sharp CAD edges and cutout rims stay crisp and closed.

    Returns vertices (m, 3) and faces (k, 3).
    """
    verts, faces = index_mesh(tris)
    return _decimate_indexed(verts, faces, max_triangles)


def _hex_to_rgb(color):
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0


def _project_view(points, view, center, half_size, pixels=340):
    """Project surface samples into an orthographic depth buffer in O(N) time."""
    if isinstance(view, str):
        view = VIEWS[view]
    right, up, near = [np.asarray(v, dtype=float) for v in view]
    center = np.asarray(center, dtype=float)

    scale = pixels / (2.0 * half_size)
    x_proj = points @ right - float(center @ right)
    y_proj = points @ up - float(center @ up)
    ix = np.floor((x_proj + half_size) * scale).astype(np.intp)
    iy = np.floor((half_size - y_proj) * scale).astype(np.intp)

    ok_idx = np.flatnonzero((ix >= 0) & (ix < pixels) & (iy >= 0) & (iy < pixels))
    zbuf = np.full((pixels, pixels), -np.inf, dtype=float)
    if len(ok_idx) == 0:
        return zbuf, np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), (right, up, near)

    pix = iy[ok_idx] * pixels + ix[ok_idx]
    depth = points[ok_idx] @ near - float(center @ near)
    zbuf_flat = zbuf.ravel()
    np.maximum.at(zbuf_flat, pix, depth)
    win_local = np.flatnonzero(depth == zbuf_flat[pix])
    return zbuf, ok_idx[win_local], pix[win_local], (right, up, near)


def _shade_projected_view(proj, normals, rgb, pixels=340):
    """Shade winning samples of a pre-projected view and apply 2-pass pinhole fill."""
    zbuf_in, win_orig, win_pix, (right, up, near) = proj
    zbuf = zbuf_in.copy()
    image = np.ones((pixels, pixels, 3), dtype=float)
    if len(win_orig) == 0:
        return image, zbuf

    light = near + 0.35 * up + 0.25 * right
    light /= np.linalg.norm(light)
    shade = 0.4 + 0.6 * np.clip(normals[win_orig] @ light, 0.0, 1.0)
    rgb_arr = np.asarray(rgb, dtype=float)
    if rgb_arr.ndim == 1:
        colors = shade[:, None] * rgb_arr[None, :]
    else:
        colors = rgb_arr[win_orig] * shade[:, None]
    image.reshape(-1, 3)[win_pix] = colors

    # Fill isolated 1-2 pixel sampling pinholes (where samples missed the front
    # surface and fell through to a far backface or background) without blurring
    # silhouettes or step edges (which have at most 3-5 closer neighbors).
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for _ in range(2):
        center_z = zbuf[1:-1, 1:-1]
        nbr_z = np.stack(
            [
                zbuf[1 + dy : pixels - 1 + dy, 1 + dx : pixels - 1 + dx]
                for dy, dx in offsets
            ]
        )
        closer = np.isfinite(nbr_z) & (nbr_z > center_z[None] + 5.0)
        n_closer = closer.sum(0)
        fill = n_closer >= 6
        if not fill.any():
            break
        nbr_img = np.stack(
            [
                image[1 + dy : pixels - 1 + dy, 1 + dx : pixels - 1 + dx]
                for dy, dx in offsets
            ]
        )
        safe_count = np.maximum(n_closer, 1)
        image[1:-1, 1:-1][fill] = (
            (nbr_img * closer[..., None]).sum(0)[fill] / safe_count[fill, None]
        )
        zbuf[1:-1, 1:-1][fill] = (
            np.where(closer, nbr_z, 0.0).sum(0)[fill] / safe_count[fill]
        )
    return image, zbuf


def render_view(points, normals, rgb, view, center, half_size, pixels=340):
    """Orthographic shaded rendering of surface samples.

    Returns an image (pixels, pixels, 3) and a depth buffer (larger is closer to the
    viewer, -inf where nothing was drawn). `view` is the name of one of the VIEWS
    or a tuple (image right, image up, towards the viewer).
    """
    proj = _project_view(points, view, center, half_size, pixels=pixels)
    return _shade_projected_view(proj, normals, rgb, pixels=pixels)


def head_measurements(points):
    """Approximate head size from surface samples of the aligned head model.

    The head circumference is the largest perimeter of the convex hull of horizontal
    slabs of the head, between 30 and 100 mm below the top of the head (a tape
    measure follows the convex hull). Breadth and length are the extent of that slab.
    """
    top = np.percentile(points[:, 1], 99.9)
    best = None
    for below in np.arange(30.0, 100.1, 5.0):
        slab = points[np.abs(points[:, 1] - (top - below)) < 2.5][:, [0, 2]]
        if len(slab) < 20:
            continue
        try:
            hull = ConvexHull(slab)
        except Exception:
            continue
        ring = slab[hull.vertices]
        perimeter = np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1).sum()
        if best is None or perimeter > best["circumference"]:
            best = dict(
                circumference=float(perimeter),
                breadth=float(np.ptp(slab[:, 0])),
                length=float(np.ptp(slab[:, 1])),
                mm_below_top=float(below),
            )
    return best


def analyze_fit(
    head_points, case_tris, customization_tris, rng, expand_head_model=0.0
):
    """Classify surface samples of the head with respect to the headcase.

    Returns
    -------
    wall : array (n,)
        Thickness (mm) of headcase material between the head and the closest outer
        surface of the headcase. NaN where the head is not covered by the headcase.
    poke : boolean array (n,)
        True where the head sticks out of the back half of the headcase.
    back : boolean array (n,)
        True for the samples in the back half of the headcase, above the neck.
    """
    case_distance = SignedDistance(case_tris, rng)
    signed = case_distance(head_points) + float(expand_head_model)
    removed = np.zeros(len(head_points), dtype=bool)
    if customization_tris is not None and (
        triangle_normals_areas(customization_tris)[1].sum() > 0
    ):
        # only the points inside the bounding box can be inside the customizations
        corners = customization_tris.reshape(-1, 3)
        inside_box = np.flatnonzero(
            np.all(
                (head_points >= corners.min(0)) & (head_points <= corners.max(0)),
                axis=1,
            )
        )
        if len(inside_box):
            # The customizations are several closed bodies that overlap. The sign of
            # the distance to the closest surface is only valid for one closed body,
            # so each body is tested on its own within its tight bounding box.
            box_pts = head_points[inside_box]
            inside = np.zeros(len(inside_box), dtype=bool)
            for body in split_bodies(customization_tris):
                if not (triangle_normals_areas(body)[1].sum() > 0):
                    continue
                bc = body.reshape(-1, 3)
                in_body_box = np.flatnonzero(
                    np.all((box_pts >= bc.min(0)) & (box_pts <= bc.max(0)), axis=1)
                )
                if len(in_body_box) == 0:
                    continue
                distance = SignedDistance(body, rng, n_samples=100000)
                inside[in_body_box] |= distance(box_pts[in_body_box]) < 0
            removed[inside_box] = inside
    covered = (signed < 0) & ~removed
    wall = np.where(covered, -signed, np.nan)
    # In the back half of the headcase the only opening is at the bottom (neck).
    # A head that sticks out anywhere else is too big or misaligned.
    # The bottom is taken from a low percentile of the surface samples and not from
    # the vertices: stray tiny/zero-area components far below the model (as in
    # s64.stl) are ignored deterministically.
    bottom = float(np.percentile(case_distance.points[:, 1], 0.01))
    back = (head_points[:, 2] < 0) & (head_points[:, 1] > bottom + BOTTOM_MARGIN)
    poke = back & (signed > 0.5) & ~removed
    return wall, poke, back


def _new_figure(figsize):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig


def _figure_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor="white")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _grid(images):
    fig = _new_figure((10.5, 7.3))
    axes = fig.subplots(2, 3)
    for ax, (name, image) in zip(axes.ravel(), images.items()):
        ax.imshow(np.clip(image, 0, 1), interpolation="bilinear")
        ax.set_title(name, fontsize=11, color=INK)
        ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.12, wspace=0.03)
    return fig


def figure_overview(head, case, center, half_size, _head_proj=None):
    """Head model (gray) seen through the translucent headcase block (blue)."""
    images = {}
    head_rgb = _hex_to_rgb("#b9b9b9")
    case_rgb = _hex_to_rgb(BLUE)
    for view in VIEWS:
        if _head_proj is not None and view in _head_proj:
            h_img, h_z = _shade_projected_view(_head_proj[view], head[1], head_rgb)
        else:
            h_img, h_z = render_view(head[0], head[1], head_rgb, view, center, half_size)
        c_img, c_z = render_view(case[0], case[1], case_rgb, view, center, half_size)
        in_front = (c_z > h_z)[..., None]
        images[view] = np.where(in_front, 0.3 * c_img + 0.7 * h_img, h_img)
    fig = _grid(images)
    fig.text(
        0.5,
        0.04,
        "Gray: aligned head model. Blue: headcase block before carving (translucent).\n"
        "The face should look out of the opening at the front, the top of the head "
        "should point up.",
        ha="center",
        fontsize=10,
        color="#666666",
    )
    return fig


def wall_colors(wall, poke):
    """RGB colors (n, 3) showing the wall thickness around samples of the head."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    cmap = LinearSegmentedColormap.from_list("wall", SEQUENTIAL)
    rgb = cmap(Normalize(0, MAX_WALL_SHOWN)(np.nan_to_num(wall)))[:, :3]
    rgb[np.isnan(wall)] = _hex_to_rgb(GRAY)
    rgb[poke] = _hex_to_rgb(CRITICAL)
    return rgb


def figure_wall(head, wall, poke, center, half_size, _head_proj=None, _rgb=None):
    """Head model colored by the thickness of the headcase wall around it."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Patch

    cmap = LinearSegmentedColormap.from_list("wall", SEQUENTIAL)
    norm = Normalize(0, MAX_WALL_SHOWN)
    rgb = wall_colors(wall, poke) if _rgb is None else _rgb
    if _head_proj is not None:
        images = {
            view: _shade_projected_view(_head_proj[view], head[1], rgb)[0]
            for view in VIEWS
        }
    else:
        images = {
            view: render_view(head[0], head[1], rgb, view, center, half_size)[0]
            for view in VIEWS
        }
    fig = _grid(images)
    cax = fig.add_axes([0.08, 0.075, 0.38, 0.022])
    cbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal"
    )
    cbar.set_label(
        "Headcase wall thickness around the head (mm, {:g} or more is lightest)".format(
            MAX_WALL_SHOWN
        ),
        fontsize=9,
        color="#666666",
    )
    cbar.ax.tick_params(labelsize=8, colors="#666666")
    cbar.outline.set_visible(False)
    fig.legend(
        handles=[
            Patch(color=GRAY, label="Not covered (openings, customizations)"),
            Patch(color=CRITICAL, label="Head sticks out of the headcase"),
        ],
        loc="lower right",
        bbox_to_anchor=(0.97, 0.02),
        fontsize=9,
        frameon=False,
        labelcolor="#666666",
    )
    return fig


# Blender rotates the parts before saving them, so that they lie flat on the print bed
# (see blender_code.py). For each part: the directions, in the coordinates of the saved
# file, that point to the top of the head, to the face, and out of the carved side
# (towards a viewer looking into the head cavity).
PART_ORIENTATIONS = dict(
    front=((0, 0, -1), (0, 1, 0), (0, -1, 0)),
    back=((0, 0, -1), (0, 1, 0), (0, 1, 0)),
    front_bottom=((0, 0, -1), (0, 1, 0), (0, -1, 0)),
    back_bottom=((0, 0, -1), (0, 1, 0), (0, 1, 0)),
    front_top=((0, 1, 0), (0, 0, 1), (0, -1, 0)),
    back_top=((0, -1, 0), (0, 0, -1), (0, 1, 0)),
)
# The cubes that cut the parts out of the headcase block, and the extra translation
# applied to each part after rotating it around the cube center (see blender_code.py).
# Each entry is (cube_center, half_size, translation), in headcase coordinates.
PART_CUBES = dict(
    front=((0, 0, 200), 199.9, (0, 0, 0)),
    back=((0, 0, -200), 199.9, (0, 0, 0)),
    front_bottom=((0, -20, 100), 99.9, (0, 0, 0)),
    back_bottom=((0, -20, -100), 99.9, (0, 0, 200)),
    front_top=((0, 180, 100), 99.9, (0, 0, 0)),
    back_top=((0, 180, -100), 99.9, (0, 0, 0)),
)
# A different color for every part in the 3D view of the assembled parts
PART_COLORS = dict(
    front=BLUE,
    back="#0aa39a",
    front_bottom=BLUE,
    back_bottom="#0aa39a",
    front_top="#8d5bd6",
    back_top="#f2a20c",
)


def place_part(name, points=None, case_bounds=None):
    """Exact rigid transform that puts a part back where it was cut from the headcase.

    In ``blender_code.py``, each part is cut with a cube centered at ``c``
    (`PART_CUBES`), rotated around ``c`` (`PART_ORIENTATIONS`), and optionally
    translated by ``shift``. This returns the exact inverse transform.

    Parameters
    ----------
    name : str
        Name of the part file (for example ``front.stl``).
    points : array (n, 3) or None
        Optional vertices or surface samples of the part, in the coordinates of
        the part file. When given, they are checked to lie inside the part's
        cutting cube (and inside `case_bounds`, if given).
    case_bounds : tuple of (low, high) or None
        Optional bounding box ``(min_xyz, max_xyz)`` of the headcase block, used
        with `points` to reject parts that do not match this headcase.

    Returns
    -------
    (rotation, translation), such that ``points @ rotation.T + translation`` are the
    points in the coordinates of the headcase, or None if the part is unknown or
    fails the bounds check.
    """
    key = os.path.splitext(os.path.basename(name))[0]
    if key not in PART_ORIENTATIONS or key not in PART_CUBES:
        return None
    head_up, head_front, _ = PART_ORIENTATIONS[key]
    up, front = np.array(head_up, dtype=float), np.array(head_front, dtype=float)
    # the columns are the directions of x, y, z of the headcase in the part file
    rotation = np.column_stack([np.cross(up, front), up, front]).T
    cube_center, half, shift = PART_CUBES[key]
    cube_center = np.array(cube_center, dtype=float)
    shift = np.array(shift, dtype=float)
    # Blender: saved = (original - c) @ rotation + c + shift
    # Inverse: original = (saved - c - shift) @ rotation.T + c
    translation = cube_center - (cube_center + shift) @ rotation.T
    if points is not None:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) == 0:
            return None
        placed = pts @ rotation.T + translation
        tol = 1.0  # mm
        in_cube = np.all(np.abs(placed - cube_center) <= half + tol, axis=1)
        if np.mean(in_cube) < 0.99:
            return None
        if case_bounds is not None:
            low = np.asarray(case_bounds[0], dtype=float)
            high = np.asarray(case_bounds[1], dtype=float)
            in_case = np.all((placed >= low - tol) & (placed <= high + tol), axis=1)
            if np.mean(in_case) < 0.99:
                return None
    return rotation, translation


def part_view(name, points):
    """How to look at a part: from its carved side, with the top of the head up.

    Returns the center and extent of the part (from surface samples `points`), the
    direction that is shown up, and the direction that points out of the carved
    side (towards the viewer). The part is seen along its thinnest dimension.
    """
    low, high = points.min(0), points.max(0)
    center, extent = (low + high) / 2, high - low
    head_up, head_front, carved_near = PART_ORIENTATIONS.get(
        os.path.splitext(os.path.basename(name))[0], (None, None, None)
    )
    if carved_near is not None:
        near = np.array(carved_near, dtype=float)
        thin = int(np.argmax(np.abs(near)))
    else:
        thin = int(np.argmin(extent))
        # fallback for custom part names: the cut face is usually flat
        at_low = np.mean(points[:, thin] < low[thin] + 0.5)
        at_high = np.mean(points[:, thin] > high[thin] - 0.5)
        near = np.zeros(3)
        near[thin] = -1.0 if at_low > at_high else 1.0
    others = [axis for axis in range(3) if axis != thin]
    up_axis = max(others, key=lambda axis: extent[axis])
    up = np.zeros(3)
    up[up_axis] = 1.0
    # show the part with the top of the head up (or the face up, when looking
    # along the vertical axis of the head)
    for direction in (head_up, head_front):
        if direction is not None and direction[thin] == 0:
            up = np.array(direction, dtype=float)
            break
    return center, extent, up, near


def figure_parts(parts_tris, rng):
    """The generated parts as they will be printed, each seen from its two sides.

    Every part is shown along its thinnest dimension: once looking at the flat face
    where it was cut from the other parts (the carved side, where the head sits), and
    once from the opposite side (the outside, which touches the head coil).
    """
    if not parts_tris:
        return _new_figure((10.5, 1.0))
    images = []
    rgb = _hex_to_rgb(BLUE)
    for name, tris in parts_tris.items():
        points, normals = sample_surface(tris, 1200000, rng)
        center, extent, up, near = part_view(name, points)
        for label, direction in (("carved side", near), ("outside", -near)):
            view = (np.cross(up, direction), up, direction)
            image, _ = render_view(
                points, normals, rgb, view, center, 0.53 * extent.max(), pixels=300
            )
            images.append(("{}: {}".format(name, label), image))

    ncols = 4 if len(images) > 4 else 2
    nrows = int(np.ceil(len(images) / ncols))
    fig = _new_figure((10.5, 10.5 / ncols * nrows + 0.3))
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, image) in zip(axes.ravel(), images):
        ax.imshow(np.clip(image, 0, 1), interpolation="bilinear")
        ax.set_title(title, fontsize=11 if ncols == 2 else 9, color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.03)
    return fig


def figure_slices(head_points, case_points, custom_points, center):
    """Outlines of head, headcase and customizations on three orthogonal planes."""
    planes = [
        ("Midline slice (x = 0)", 0, 0.0, 2, 1, "z (back - front)", "y (bottom - top)"),
        (
            "Slice across the ears (z = {:.0f})".format(center[2] + 0.0),
            2,
            center[2],
            0,
            1,
            "x (left - right)",
            "y (bottom - top)",
        ),
        (
            "Horizontal slice (y = {:.0f})".format(center[1] + 0.0),
            1,
            center[1],
            0,
            2,
            "x (left - right)",
            "z (back - front)",
        ),
    ]
    series = [("Headcase block", case_points, BLUE), ("Head model", head_points, INK)]
    if custom_points is not None:
        series.insert(1, ("Customizations (removed)", custom_points, ORANGE))
    fig = _new_figure((10.5, 4.3))
    axes = fig.subplots(1, 3)
    for ax, (title, axis, value, a, b, xlabel, ylabel) in zip(axes, planes):
        for label, points, color in series:
            sel = np.abs(points[:, axis] - value) < 1.0
            ax.scatter(
                points[sel, a], points[sel, b], s=1.5, color=color, linewidths=0,
                label=label, rasterized=True,
            )
        ax.set_aspect("equal")
        ax.set_xlim(-150, 150)
        ax.set_ylim(-150, 150)
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_xlabel(xlabel + " (mm)", fontsize=9, color="#666666")
        ax.set_ylabel(ylabel + " (mm)", fontsize=9, color="#666666")
        ax.tick_params(labelsize=8, colors="#666666")
        ax.grid(color="#e7e7e7", linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(GRAY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=len(series), frameon=False,
        fontsize=9, markerscale=6, labelcolor="#666666",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def encode_mesh(verts, faces, colors=None):
    """Compact form of a mesh for the interactive 3D views (decoded by VIEWER_JS).

    The faces are stored as differences between consecutive vertex indices (int32),
    the vertices as 16-bit integers on a grid spanning the mesh (steps of less than
    0.01 mm for a headcase), the optional colors (n, 3), between 0 and 1, as 8-bit
    RGB. Everything is gzip-compressed and base64-encoded.
    """
    verts = np.asarray(verts, dtype=float).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    low = verts.min(0) if len(verts) else np.zeros(3)
    span = verts.max(0) - low if len(verts) else np.zeros(3)
    scale = np.maximum(span, 1e-6) / 65535.0
    grid = np.round((verts - low) / scale).astype("<u2")
    delta = np.diff(faces.reshape(-1), prepend=0).astype("<i4")
    chunks = [delta.tobytes(), grid.tobytes()]
    if colors is not None:
        rgb = np.round(255 * np.clip(np.asarray(colors, dtype=float), 0, 1))
        chunks.append(rgb.astype(np.uint8).tobytes())
    data = gzip.compress(b"".join(chunks), compresslevel=6, mtime=0)
    return dict(
        vertices=len(verts),
        faces=len(faces),
        offset=[float(x) for x in low],
        scale=[float(x) for x in scale],
        colors=colors is not None,
        data=base64.b64encode(data).decode("ascii"),
    )


def decode_mesh(mesh):
    """Vertices, faces and colors (or None) of a mesh stored by `encode_mesh`."""
    raw = gzip.decompress(base64.b64decode(mesh["data"]))
    n_index, n_verts = 3 * mesh["faces"], mesh["vertices"]
    faces = np.cumsum(np.frombuffer(raw, "<i4", n_index)).reshape(-1, 3)
    grid = np.frombuffer(raw, "<u2", 3 * n_verts, 4 * n_index).reshape(-1, 3)
    verts = np.array(mesh["offset"]) + grid * np.array(mesh["scale"])
    colors = None
    if mesh["colors"]:
        colors = np.frombuffer(raw, np.uint8, 3 * n_verts, 4 * n_index + 6 * n_verts)
        colors = colors.reshape(-1, 3) / 255.0
    return verts, faces, colors


def _viewer_view(center, radius, right, up, toward, presets, turn=30.0, tilt=15.0):
    """Camera settings of a 3D view.

    The view starts from direction `toward`, turned by `turn` degrees towards
    `right` and tilted by `tilt` degrees towards `up`. Dragging the mouse sideways
    turns the model around `up`. `presets` maps names of the buttons to
    (right, up, towards the viewer) directions.
    """
    right, up, toward = (np.asarray(v, dtype=float) for v in (right, up, toward))
    turn, tilt = np.radians(turn), np.radians(tilt)
    start = np.cos(tilt) * (np.cos(turn) * toward + np.sin(turn) * right)
    start = start + np.sin(tilt) * up
    return dict(
        center=[float(x) for x in center],
        radius=float(radius),
        axis=up.tolist(),
        start=dict(up=up.tolist(), toward=start.tolist()),
        presets=[
            dict(name=name, up=[float(x) for x in u], toward=[float(x) for x in t])
            for name, (_, u, t) in presets.items()
        ],
    )


def viewer_html(
    element_id, layers, view=None, exclusive=False, legend=None, explode=None
):
    """HTML of an interactive 3D view (needs VIEWER_JS in the page).

    `layers` is a list of dicts with the name, color, opacity and mesh (from
    `encode_mesh`) of each model; optional keys: `visible` (bool) and
    `colors_label` (label of the checkbox that shows the colors of the mesh). With
    `exclusive`, one layer is shown at a time and every layer has its own `view`
    (from `_viewer_view`); otherwise all layers share `view`. With `explode`
    (dict with the `label` of a slider, the `distance` in mm at the end of the
    slider, and its `start` between 0 and 1), the layers that have an `explode`
    direction are moved along it by the slider.
    """
    config = dict(
        layers=layers, view=view, exclusive=exclusive, legend=legend, explode=explode
    )
    # "<" is escaped so that no text in the data can end the script element
    data = json.dumps(config, separators=(",", ":")).replace("<", "\\u003c")
    return (
        "<div class='viewer' data-config='{id}-data'><canvas aria-label='Interactive "
        "3D view'></canvas><div class='viewer-legend' hidden></div>"
        "<div class='viewer-bar'></div><p class='viewer-msg' hidden></p>"
        "<noscript><p class='viewer-msg'>Turn on JavaScript to rotate the models."
        "</p></noscript></div>"
        "<script type='application/json' id='{id}-data'>{data}</script>"
    ).format(id=element_id, data=data)


def scene_viewer_html(
    head,
    case_tris,
    custom_tris,
    center,
    head_colors=None,
    _case_mesh=None,
    _custom_mesh=None,
):
    """Interactive 3D view of the head model inside the headcase.

    `head` is the decimated head model (vertices, faces). `head_colors` is None or a
    function that maps vertices (n, 3) of the head model to RGB colors (n, 3)
    showing the wall thickness.
    """
    layers = []
    # robust extent of the models: ignore stray tiny components
    extent = []
    verts, faces = head
    extent.append(np.percentile(np.linalg.norm(verts - center, axis=1), 99.9))
    layers.append(
        dict(
            name="Head model",
            color="#b9b9b9",
            opacity=1.0,
            mesh=encode_mesh(
                verts, faces, None if head_colors is None else head_colors(verts)
            ),
        )
    )
    if head_colors is not None:
        layers[-1]["colors_label"] = "Color by wall thickness"
    if custom_tris is not None:
        verts, faces = (
            _custom_mesh
            if _custom_mesh is not None
            else decimate(custom_tris, VIEWER_TRIANGLES["customizations"])
        )
        if len(faces):
            extent.append(np.linalg.norm(verts - center, axis=1).max())
            layers.append(
                dict(
                    name="Customizations (removed)",
                    color=ORANGE,
                    opacity=0.45,
                    mesh=encode_mesh(verts, faces),
                )
            )
    verts, faces = (
        _case_mesh
        if _case_mesh is not None
        else decimate(case_tris, VIEWER_TRIANGLES["case"])
    )
    layers.append(
        dict(name="Headcase block", color=BLUE, opacity=0.22, mesh=encode_mesh(verts, faces))
    )
    extent.append(np.percentile(np.linalg.norm(verts - center, axis=1), 99.5))
    view = _viewer_view(center, max(extent), *VIEWS["Front"], presets=VIEWS)
    legend = None
    if head_colors is not None:
        legend = dict(
            gradient=SEQUENTIAL,
            low="0 mm",
            high="{:g} mm or more".format(MAX_WALL_SHOWN),
            label="Wall thickness",
            items=[
                [GRAY, "Not covered (openings, customizations)"],
                [CRITICAL, "Head sticks out"],
            ],
        )
    return viewer_html("viewer-headcase", layers, view=view, legend=legend)


def parts_viewer_html(
    parts_tris,
    rng,
    head=None,
    center=None,
    case_bounds=None,
    _part_meshes=None,
):
    """Interactive 3D view of the generated parts.

    When all the parts can be put back where they were cut from the headcase block
    (`place_part`), they are shown assembled around the head model (`head`:
    decimated vertices and faces), with a slider that moves them apart. Otherwise,
    they are shown one at a time, as they will be printed.

    Returns the HTML and whether the parts are assembled.
    """
    placed = {
        name: place_part(name, tris.reshape(-1, 3), case_bounds)
        for name, tris in parts_tris.items()
    }
    if placed and all(p is not None for p in placed.values()):
        return (
            _assembled_parts_html(
                parts_tris, placed, head, center, _part_meshes=_part_meshes
            ),
            True,
        )

    layers = []
    for name, tris in parts_tris.items():
        points = sample_surface(tris, 200000, rng)[0]
        part_center, extent, up, near = part_view(name, points)
        right = np.cross(up, near)
        presets = {"Carved side": (right, up, near), "Outside": (-right, up, -near)}
        verts, faces = (
            _part_meshes[name]
            if _part_meshes is not None and name in _part_meshes
            else decimate(tris, VIEWER_TRIANGLES["part"])
        )
        layers.append(
            dict(
                name=name,
                color=BLUE,
                opacity=1.0,
                mesh=encode_mesh(verts, faces),
                view=_viewer_view(
                    part_center, 0.5 * np.linalg.norm(extent), right, up, near,
                    presets, turn=25.0, tilt=20.0,
                ),
            )
        )
    return viewer_html("viewer-parts", layers, exclusive=True), False


def _assembled_parts_html(parts_tris, placed, head, center, _part_meshes=None):
    layers, part_centers, placed_verts = [], [], []
    for name, tris in parts_tris.items():
        rotation, translation = placed[name]
        verts, faces = (
            _part_meshes[name]
            if _part_meshes is not None and name in _part_meshes
            else decimate(tris, VIEWER_TRIANGLES["part"])
        )
        verts = verts @ rotation.T + translation
        placed_verts.append(verts)
        part_centers.append((verts.min(0) + verts.max(0)) / 2)
        key = os.path.splitext(os.path.basename(name))[0]
        layers.append(
            dict(
                name=name,
                color=PART_COLORS.get(key, BLUE),
                opacity=1.0,
                mesh=encode_mesh(verts, faces),
            )
        )
    # each part moves away from the middle of the headcase when separated
    middle = np.mean(part_centers, axis=0)
    if center is None:
        center = middle
    extent = [
        np.percentile(np.linalg.norm(verts - center, axis=1), 99.5)
        for verts in placed_verts
    ]
    for layer, part_center in zip(layers, part_centers):
        direction = part_center - middle
        direction /= max(np.linalg.norm(direction), 1e-9)
        layer["explode"] = [float(x) for x in direction]
    if head is not None:
        layers.insert(
            0,
            dict(
                name="Head model",
                color="#b9b9b9",
                opacity=1.0,
                mesh=encode_mesh(*head),
            ),
        )
    radius = max(extent)
    view = _viewer_view(center, 1.3 * radius, *VIEWS["Front"], presets=VIEWS)
    return viewer_html(
        "viewer-parts",
        layers,
        view=view,
        explode=dict(label="Separate the parts", distance=0.6 * radius, start=0.4),
    )


# Interactive 3D views (WebGL 2), drawn in the browser: no server is needed. The
# models are stored in the page by `encode_mesh`.
VIEWER_JS = r"""
(() => {
  "use strict";
  const FOV = (30 * Math.PI) / 180;
  const VERTEX = `#version 300 es
uniform mat4 modelView, projection;
uniform vec3 offset;
in vec3 position, normal, color;
out vec3 vPosition, vNormal, vColor;
void main() {
  vec4 p = modelView * vec4(position + offset, 1.0);
  vPosition = p.xyz;
  vNormal = mat3(modelView) * normal;
  vColor = color;
  gl_Position = projection * p;
}`;
  const FRAGMENT = `#version 300 es
precision highp float;
in vec3 vPosition, vNormal, vColor;
uniform vec3 tint;
uniform float alpha, useColors;
out vec4 fragColor;
void main() {
  vec3 eye = normalize(-vPosition);
  vec3 face = normalize(cross(dFdx(vPosition), dFdy(vPosition)));
  if (dot(face, eye) < 0.0) face = -face;
  vec3 n = normalize(vNormal);
  if (dot(n, face) < 0.0) n = -n;
  vec3 light = normalize(vec3(0.25, 0.35, 1.0));
  float diffuse = max(dot(n, light), 0.0);
  float shine = pow(max(dot(reflect(-light, n), eye), 0.0), 40.0);
  vec3 base = mix(tint, vColor, useColors);
  fragColor = vec4(base * (0.4 + 0.6 * diffuse) + 0.12 * shine, alpha);
}`;

  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const unit = (a) => scale(a, 1 / (Math.hypot(a[0], a[1], a[2]) || 1));
  const rotate = (v, k, angle) => {
    // Rodrigues' rotation of v around the unit vector k
    const c = Math.cos(angle), s = Math.sin(angle);
    return add(add(scale(v, c), scale(cross(k, v), s)), scale(k, dot(k, v) * (1 - c)));
  };
  const hexColor = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);

  async function decode(mesh) {
    const text = atob(mesh.data);
    const packed = new Uint8Array(text.length);
    for (let i = 0; i < text.length; i++) packed[i] = text.charCodeAt(i);
    const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
    const raw = await new Response(stream).arrayBuffer();
    const nFaces = mesh.faces, nIndex = 3 * nFaces, nVerts = mesh.vertices;
    const delta = new Int32Array(raw, 0, nIndex);
    const index = new Uint32Array(nIndex);
    for (let i = 0, last = 0; i < nIndex; i++) index[i] = last += delta[i];
    const grid = new Uint16Array(raw, 4 * nIndex, 3 * nVerts);
    const pos = new Float32Array(3 * nVerts);
    for (let i = 0; i < 3 * nVerts; i++) {
      pos[i] = mesh.offset[i % 3] + grid[i] * mesh.scale[i % 3];
    }
    const col = mesh.colors ? new Uint8Array(raw, 4 * nIndex + 6 * nVerts, 3 * nVerts) : null;
    // Angle-weighted auto-smooth normals: blend only across incident faces within
    // ~37 deg of the corner's face normal (cos > 0.8), so sharp CAD edges stay crisp.
    const fn = new Float32Array(3 * nFaces);
    const ang = new Float32Array(nIndex);
    const head = new Int32Array(nVerts).fill(-1);
    const next = new Int32Array(nIndex);
    const cornerAngle = (ux, uy, uz, vx, vy, vz, lu, lv) => {
      if (lu === 0 || lv === 0) return 0;
      const c = (ux * vx + uy * vy + uz * vz) / (lu * lv);
      return Math.acos(Math.max(-1, Math.min(1, c)));
    };
    for (let f = 0; f < nFaces; f++) {
      const k = 3 * f;
      const ia = index[k], ib = index[k + 1], ic = index[k + 2];
      next[k] = head[ia]; head[ia] = k;
      next[k + 1] = head[ib]; head[ib] = k + 1;
      next[k + 2] = head[ic]; head[ic] = k + 2;
      const a = 3 * ia, b = 3 * ib, c = 3 * ic;
      const abx = pos[b] - pos[a], aby = pos[b + 1] - pos[a + 1], abz = pos[b + 2] - pos[a + 2];
      const acx = pos[c] - pos[a], acy = pos[c + 1] - pos[a + 1], acz = pos[c + 2] - pos[a + 2];
      const bcx = pos[c] - pos[b], bcy = pos[c + 1] - pos[b + 1], bcz = pos[c + 2] - pos[b + 2];
      const nx = aby * acz - abz * acy, ny = abz * acx - abx * acz, nz = abx * acy - aby * acx;
      const nl = Math.hypot(nx, ny, nz);
      if (nl > 0) {
        fn[k] = nx / nl; fn[k + 1] = ny / nl; fn[k + 2] = nz / nl;
      } else {
        fn[k + 2] = 1;
      }
      const lab = Math.hypot(abx, aby, abz), lac = Math.hypot(acx, acy, acz), lbc = Math.hypot(bcx, bcy, bcz);
      ang[k] = cornerAngle(abx, aby, abz, acx, acy, acz, lab, lac);
      ang[k + 1] = cornerAngle(-abx, -aby, -abz, bcx, bcy, bcz, lab, lbc);
      ang[k + 2] = cornerAngle(-acx, -acy, -acz, -bcx, -bcy, -bcz, lac, lbc);
    }
    const position = new Float32Array(3 * nIndex);
    const normal = new Float32Array(3 * nIndex);
    const colors = col ? new Uint8Array(3 * nIndex) : null;
    for (let k = 0; k < nIndex; k++) {
      const v = index[k], v3 = 3 * v, k3 = 3 * k, f3 = 3 * ((k / 3) | 0);
      position[k3] = pos[v3]; position[k3 + 1] = pos[v3 + 1]; position[k3 + 2] = pos[v3 + 2];
      if (colors) {
        colors[k3] = col[v3]; colors[k3 + 1] = col[v3 + 1]; colors[k3 + 2] = col[v3 + 2];
      }
      const fx = fn[f3], fy = fn[f3 + 1], fz = fn[f3 + 2];
      let nx = 0, ny = 0, nz = 0;
      for (let j = head[v]; j >= 0; j = next[j]) {
        const g3 = 3 * ((j / 3) | 0);
        const gx = fn[g3], gy = fn[g3 + 1], gz = fn[g3 + 2];
        if (fx * gx + fy * gy + fz * gz > 0.8) {
          const w = ang[j];
          nx += gx * w; ny += gy * w; nz += gz * w;
        }
      }
      const nl = Math.hypot(nx, ny, nz);
      if (nl > 0) {
        normal[k3] = nx / nl; normal[k3 + 1] = ny / nl; normal[k3 + 2] = nz / nl;
      } else {
        normal[k3] = fx; normal[k3 + 1] = fy; normal[k3 + 2] = fz;
      }
    }
    return { count: nIndex, position, normal, colors };
  }

  function program(gl) {
    const prog = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        throw new Error(gl.getShaderInfoLog(shader));
      }
      gl.attachShader(prog, shader);
    }
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    return prog;
  }

  function element(tag, props, children) {
    const el = Object.assign(document.createElement(tag), props || {});
    for (const child of children || []) el.append(child);
    return el;
  }

  async function setup(root, config) {
    const canvas = root.querySelector("canvas");
    const bar = root.querySelector(".viewer-bar");
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: true });
    if (!gl || typeof DecompressionStream === "undefined") throw new Error("WebGL 2 is not available");
    const prog = program(gl);
    const attrib = (name) => gl.getAttribLocation(prog, name);
    const uniform = (name) => gl.getUniformLocation(prog, name);
    const loc = { position: attrib("position"), normal: attrib("normal"), color: attrib("color") };

    const layers = [];
    for (const spec of config.layers) {
      const mesh = await decode(spec.mesh);
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const buffer = (location, data, type, normalized) => {
        if (location < 0) return;
        gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
        gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(location);
        gl.vertexAttribPointer(location, 3, type, normalized, 0, 0);
      };
      buffer(loc.position, mesh.position, gl.FLOAT, false);
      buffer(loc.normal, mesh.normal, gl.FLOAT, false);
      if (mesh.colors) buffer(loc.color, mesh.colors, gl.UNSIGNED_BYTE, true);
      gl.bindVertexArray(null);
      layers.push({
        spec, vao, count: mesh.count, tint: hexColor(spec.color),
        visible: spec.visible !== false, useColors: false,
      });
    }

    let active = 0;  // the layer shown, when one layer is shown at a time
    let separation = config.explode ? config.explode.start : 0;
    const view = () => (config.exclusive ? layers[active].spec.view : config.view);
    const camera = {};
    let pending = false;
    const redraw = () => {
      if (!pending) {
        pending = true;
        requestAnimationFrame(draw);
      }
    };
    function orient(direction) {
      const v = view();
      camera.center = v.center.slice();
      camera.toward = unit(direction.toward);
      camera.up = unit(add(direction.up, scale(camera.toward, -dot(direction.up, camera.toward))));
      camera.right = cross(camera.up, camera.toward);
      redraw();
    }
    function reset() {
      camera.distance = (1.08 * view().radius) / Math.sin(FOV / 2);
      orient(view().start);
    }

    function draw() {
      pending = false;
      const ratio = window.devicePixelRatio || 1;
      const width = Math.max(1, Math.round(canvas.clientWidth * ratio));
      const height = Math.max(1, Math.round(canvas.clientHeight * ratio));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      gl.viewport(0, 0, width, height);
      gl.clearColor(1, 1, 1, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.useProgram(prog);
      const radius = view().radius, d = camera.distance;
      const near = Math.max(d - 2 * radius, 0.02 * d), far = d + 2 * radius;
      const f = 1 / Math.tan(FOV / 2), q = 1 / (near - far);
      gl.uniformMatrix4fv(uniform("projection"), false, new Float32Array([
        f * height / width, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * q, -1, 0, 0, 2 * far * near * q, 0,
      ]));
      const { right: r, up: u, toward: t, center: c } = camera;
      gl.uniformMatrix4fv(uniform("modelView"), false, new Float32Array([
        r[0], u[0], t[0], 0, r[1], u[1], t[1], 0, r[2], u[2], t[2], 0,
        -dot(r, c), -dot(u, c), -dot(t, c) - d, 1,
      ]));
      const shown = layers.filter((layer, i) => (config.exclusive ? i === active : layer.visible));
      // opaque models first, then the translucent ones on top
      for (const translucent of [false, true]) {
        for (const layer of shown) {
          if (layer.spec.opacity < 1 !== translucent) continue;
          gl.depthMask(!translucent);
          if (translucent) {
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          } else {
            gl.disable(gl.BLEND);
          }
          const away = layer.spec.explode || [0, 0, 0];
          const shift = config.explode ? separation * config.explode.distance : 0;
          gl.uniform3fv(uniform("offset"), scale(away, shift));
          gl.uniform3fv(uniform("tint"), layer.tint);
          gl.uniform1f(uniform("alpha"), layer.spec.opacity);
          gl.uniform1f(uniform("useColors"), layer.useColors ? 1 : 0);
          gl.bindVertexArray(layer.vao);
          gl.drawArrays(gl.TRIANGLES, 0, layer.count);
        }
      }
      gl.bindVertexArray(null);
      gl.depthMask(true);
    }

    // mouse and touch: drag to rotate, shift-drag or right-drag to move, wheel to zoom
    let drag = null;
    canvas.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, move: e.shiftKey || e.button !== 0 };
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX;
      drag.y = e.clientY;
      if (drag.move) {
        const step = (2 * camera.distance * Math.tan(FOV / 2)) / canvas.clientHeight;
        camera.center = add(camera.center, add(scale(camera.right, -dx * step), scale(camera.up, dy * step)));
      } else {
        const axis = view().axis;
        for (const k of ["right", "up", "toward"]) camera[k] = rotate(camera[k], axis, -0.008 * dx);
        for (const k of ["up", "toward"]) camera[k] = rotate(camera[k], camera.right, -0.008 * dy);
        camera.toward = unit(camera.toward);
        camera.right = unit(cross(camera.up, camera.toward));
        camera.up = cross(camera.toward, camera.right);
      }
      redraw();
    });
    for (const type of ["pointerup", "pointercancel"]) canvas.addEventListener(type, () => (drag = null));
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas.addEventListener("dblclick", reset);
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      const amount = e.deltaY * (e.deltaMode === 1 ? 30 : e.deltaMode === 2 ? 300 : 1);
      const radius = view().radius;
      camera.distance = Math.min(Math.max(camera.distance * Math.exp(0.0015 * amount), 0.3 * radius), 20 * radius);
      redraw();
    }, { passive: false });
    new ResizeObserver(redraw).observe(canvas);

    // controls
    const legend = root.querySelector(".viewer-legend");
    if (config.legend) {
      const L = config.legend;
      legend.append(
        element("span", { textContent: L.label + ": " + L.low }),
        element("span", { className: "viewer-gradient", style: "background: linear-gradient(to right, " + L.gradient.join(", ") + ")" }),
        element("span", { textContent: L.high }),
      );
      for (const [color, label] of L.items) {
        legend.append(element("span", { className: "viewer-swatch", style: "background: " + color }), element("span", { textContent: label }));
      }
    }
    const presets = element("span", { className: "viewer-presets" });
    function showPresets() {
      presets.replaceChildren(element("span", { className: "viewer-hint", textContent: "View:" }));
      for (const p of view().presets) {
        presets.append(element("button", { type: "button", textContent: p.name, onclick: () => orient(p) }));
      }
      presets.append(element("button", { type: "button", textContent: "Reset", onclick: reset }));
    }
    if (config.exclusive) {
      const select = element("select", { "aria-label": "Model" }, layers.map((layer, i) => new Option(layer.spec.name, i)));
      select.addEventListener("change", () => {
        active = Number(select.value);
        showPresets();
        reset();
      });
      bar.append(element("label", {}, ["Part: ", select]));
    } else {
      for (const layer of layers) {
        const box = element("input", { type: "checkbox", checked: layer.visible });
        box.addEventListener("change", () => {
          layer.visible = box.checked;
          redraw();
        });
        const swatch = element("span", { className: "viewer-swatch", style: "background: " + layer.spec.color });
        bar.append(element("label", {}, [box, " ", swatch, layer.spec.name]));
      }
    }
    for (const layer of layers) {
      if (!layer.spec.colors_label) continue;
      const box = element("input", { type: "checkbox" });
      box.addEventListener("change", () => {
        layer.useColors = box.checked;
        legend.hidden = !layers.some((l) => l.useColors);
        redraw();
      });
      bar.append(element("label", {}, [box, " " + layer.spec.colors_label]));
    }
    if (config.explode) {
      const slider = element("input", {
        type: "range", min: 0, max: 100, value: Math.round(100 * separation),
      });
      slider.addEventListener("input", () => {
        separation = Number(slider.value) / 100;
        redraw();
      });
      bar.append(element("label", {}, [config.explode.label + " ", slider]));
    }
    bar.append(presets);
    bar.append(element("span", {
      className: "viewer-hint",
      textContent: "Drag to rotate, shift-drag or right-drag to move, scroll to zoom, double-click to reset.",
    }));
    showPresets();
    reset();
  }

  for (const root of document.querySelectorAll(".viewer")) {
    const fail = (error) => {
      root.classList.add("failed");
      const msg = root.querySelector(".viewer-msg");
      msg.hidden = false;
      msg.textContent = "The interactive view needs a recent browser with WebGL 2 (" +
        error.message + "). The images below show the same models.";
    };
    try {
      setup(root, JSON.parse(document.getElementById(root.dataset.config).textContent)).catch(fail);
    } catch (error) {
      fail(error);
    }
  }
})();
"""


def _table(rows):
    cells = "".join(
        "<tr><th>{}</th><td>{}</td></tr>".format(html.escape(str(k)), v)
        for k, v in rows
    )
    return "<table>{}</table>".format(cells)


CSS = """
body { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif;
  color: #191919; background: #f9f9f9; margin: 0; }
main { max-width: 1000px; margin: 0 auto; padding: 24px; }
h1 { font-size: 24px; margin-bottom: 4px; }
h2 { font-size: 18px; margin-top: 36px; }
p.sub { color: #666666; margin-top: 0; }
.banner { border-radius: 8px; padding: 14px 18px; margin: 18px 0; background: #fff;
  border: 1px solid #c2c2c2; border-left-width: 8px; }
.banner.ok { border-left-color: #0aac23; }
.banner.check { border-left-color: #dc3c3d; }
.banner strong { font-size: 17px; }
.banner ul { margin: 8px 0 0 0; padding-left: 20px; }
table { border-collapse: collapse; background: #fff; }
th, td { text-align: left; padding: 6px 14px; border: 1px solid #e7e7e7;
  font-size: 14px; vertical-align: top; }
th { font-weight: 600; white-space: nowrap; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
img { max-width: 100%; background: #fff; border: 1px solid #e7e7e7;
  border-radius: 8px; }
.note { color: #666666; font-size: 14px; max-width: 760px; }
code { background: #efefef; padding: 1px 4px; border-radius: 3px; }
.viewer { background: #fff; border: 1px solid #e7e7e7; border-radius: 8px;
  overflow: hidden; }
.viewer canvas { display: block; width: 100%; height: 520px; touch-action: none;
  cursor: grab; }
.viewer canvas:active { cursor: grabbing; }
.viewer.failed canvas, .viewer.failed .viewer-bar { display: none; }
.viewer-bar, .viewer-legend { display: flex; flex-wrap: wrap; align-items: center;
  gap: 6px 14px; padding: 10px 14px; border-top: 1px solid #e7e7e7; font-size: 14px; }
.viewer-legend { gap: 6px; color: #666666; font-size: 13px; }
.viewer-legend[hidden] { display: none; }
.viewer-gradient { display: inline-block; width: 160px; height: 10px;
  border-radius: 2px; }
.viewer-swatch { display: inline-block; width: 10px; height: 10px; margin-left: 12px;
  border-radius: 2px; }
.viewer-bar label { white-space: nowrap; }
.viewer-bar .viewer-swatch { margin: 0 5px 0 2px; }
.viewer-presets { display: inline-flex; flex-wrap: wrap; align-items: center;
  gap: 4px; }
.viewer-bar button, .viewer-bar select { font: inherit; font-size: 13px;
  padding: 3px 9px; border: 1px solid #c2c2c2; border-radius: 6px;
  background: #fff; color: #191919; }
.viewer-bar button { cursor: pointer; }
.viewer-bar button:hover { background: #efefef; }
.viewer-hint { color: #666666; font-size: 13px; }
.viewer-msg { color: #666666; font-size: 14px; padding: 0 14px; }
"""


def write_qc_report(
    report_path,
    scanfile,
    casefile,
    customizations=None,
    parts=None,
    params=None,
    alignment=None,
    seed=0,
    expand_head_model=0.0,
    interactive=True,
):
    """Write the QC report (HTML) for a headcase.

    Parameters
    ----------
    report_path : str
        Path of the HTML file to write.
    scanfile : str
        Cleaned and aligned head model (stl).
    casefile : str
        Model of the headcase block for the head coil (stl).
    customizations : str or None
        Customizations file (stl).
    parts : dict or None
        Name -> path of the generated parts of the headcase (stl).
    params : dict or None
        Parameters of the pipeline, shown in the report.
    alignment : dict or None
        Information on the automatic alignment (as stored in `alignment.json`).
    seed : int
        Seed of the random sampling of the surfaces.
    expand_head_model : float
        The head model was expanded by this much (mm) before carving it.
    interactive : bool
        Add interactive 3D views of simplified models (rotated in the browser with
        WebGL, no server needed; about 1-3 MB larger report).

    Returns
    -------
    summary : dict
        Measurements and list of warnings (`summary["warnings"]`).
    """
    rng = np.random.RandomState(seed)
    head_tris = read_stl(scanfile)
    case_tris = read_stl(casefile)
    custom_tris = read_stl(customizations) if customizations else None
    if custom_tris is not None and not (
        triangle_normals_areas(custom_tris)[1].sum() > 0
    ):
        custom_tris = None

    head = sample_surface(head_tris, 2000000, rng)
    case = sample_surface(case_tris, 2000000, rng)
    custom_points = None
    if custom_tris is not None:
        custom_points = sample_surface(custom_tris, 400000, rng)[0]

    warnings = []
    summary = dict(warnings=warnings)

    # --- alignment
    if alignment is not None and alignment.get("suspect"):
        score = alignment["final_score"]
        threshold = alignment["suspect_threshold"]
        inlier_frac = alignment.get("inlier_fraction")
        min_frac = alignment.get("min_inlier_fraction", 0.25)
        low_inliers = inlier_frac is not None and not (inlier_frac >= min_frac)
        if not (score <= threshold) or not low_inliers:
            warnings.append(
                "The alignment score ({:.2f}) is higher than {:g}: the head model is "
                "probably not aligned correctly.".format(score, threshold)
            )
        if low_inliers:
            warnings.append(
                "Only {:.0f}% of the scan fits the head model (expected at least "
                "{:.0f}%): check the alignment and scale of the head model.".format(
                    100 * inlier_frac, 100 * min_frac
                )
            )

    # --- size of the head
    measures = head_measurements(head[0])
    summary["measurements"] = measures
    if measures is None:
        warnings.append("Could not measure the head model.")
    else:
        for key, (low, high) in PLAUSIBLE.items():
            if not low <= measures[key] <= high:
                warnings.append(
                    "Head {} is {:.0f} mm, outside the expected range ({}-{} mm). "
                    "Check the scale and the alignment of the head model.".format(
                        key, measures[key], low, high
                    )
                )

    # --- fit of the head in the headcase
    # computed on a subset of the samples to keep the report fast
    n_fit = 300000
    fit_points = head[0][:n_fit]
    wall, poke, back = analyze_fit(
        fit_points,
        case_tris,
        custom_tris,
        rng,
        expand_head_model=expand_head_model,
    )
    _, head_areas = triangle_normals_areas(head_tris)
    area_per_sample = head_areas.sum() / len(fit_points)
    poke_area = float(poke.sum() * area_per_sample)
    covered_fraction = float(np.mean(~np.isnan(wall)))
    back_wall = wall[back & ~np.isnan(wall)]
    thinnest = float(np.percentile(back_wall, 0.1)) if len(back_wall) else None
    summary.update(
        poke_area_mm2=poke_area, covered_fraction=covered_fraction,
        thinnest_back_wall_mm=thinnest,
    )
    if covered_fraction < 0.2:
        warnings.append(
            "Only {:.0f}% of the head model is inside the headcase.".format(
                100 * covered_fraction
            )
        )
    if poke_area > MIN_POKE_AREA:
        warnings.append(
            "The head model sticks out of the back half of the headcase "
            "({:.1f} cm², shown in red). The head is too big for this head coil or "
            "it is not aligned correctly.".format(poke_area / 100)
        )
    elif thinnest is not None and thinnest < MIN_WALL:
        warnings.append(
            "The headcase wall behind the head is very thin ({:.1f} mm). It may "
            "break or the head may not fit in the head coil.".format(thinnest)
        )

    # --- generated parts
    part_rows = []
    parts_tris = {}
    for name, path in sorted((parts or {}).items()):
        try:
            tris = read_stl(path)
        except Exception as e:  # report unreadable parts instead of crashing
            tris = np.zeros((0, 3, 3))
            print("Cannot read {}: {}".format(path, e), file=sys.stderr)
        if (
            len(tris) == 0
            or not np.all(np.isfinite(tris))
            or not (triangle_normals_areas(tris)[1].sum() > 0)
        ):
            # no triangles, or only degenerate ones
            warnings.append("The part {} is empty.".format(name))
            part_rows.append((name, 0, "-"))
        else:
            parts_tris[name] = tris
            bodies = [
                b for b in split_bodies(tris) if triangle_normals_areas(b)[1].sum() > 0
            ]
            if len(bodies) > 1:
                warnings.append(
                    "The part {} consists of {} disconnected pieces.".format(
                        name, len(bodies)
                    )
                )
            size = np.ptp(tris.reshape(-1, 3), axis=0)
            part_rows.append((name, len(tris), "{:.0f} × {:.0f} × {:.0f}".format(*size)))

    # --- figures
    # robust bounds of the surface samples: ignore stray tiny/zero-area components
    center = (
        np.percentile(case[0], 0.01, axis=0) + np.percentile(case[0], 99.99, axis=0)
    ) / 2
    center = np.round(center)
    half_size = 150.0
    fit_tree = cKDTree(
        fit_points, leafsize=64, balanced_tree=False, compact_nodes=False
    )
    head_proj = {
        view: _project_view(head[0], view, center, half_size) for view in VIEWS
    }
    # Only samples that win the depth buffer in at least one view need wall colors
    win_lists = [proj[1] for proj in head_proj.values() if len(proj[1])]
    head_wall_rgb = np.zeros((len(head[0]), 3), dtype=float)
    if win_lists:
        used_idx = np.unique(np.concatenate(win_lists))
        near_idx = np.empty(len(used_idx), dtype=np.intp)
        in_fit = used_idx < n_fit
        near_idx[in_fit] = used_idx[in_fit]
        if not np.all(in_fit):
            near_idx[~in_fit] = fit_tree.query(
                head[0][used_idx[~in_fit]], workers=-1
            )[1]
        head_wall_rgb[used_idx] = wall_colors(wall[near_idx], poke[near_idx])

    figures = [
        (
            "Head model inside the headcase",
            figure_overview(head, case, center, half_size, _head_proj=head_proj),
            "",
        ),
        (
            "Slices",
            figure_slices(head[0], case[0], custom_points, center),
            "The head model is carved out of the headcase block wherever the two "
            "overlap. The customizations are removed as well.",
        ),
        (
            "Wall thickness",
            figure_wall(
                head,
                None,
                None,
                center,
                half_size,
                _head_proj=head_proj,
                _rgb=head_wall_rgb,
            ),
            "Distance between the surface of the head model and the closest outer "
            "surface of the headcase. Thin walls are expected around the openings "
            "(face, neck, ears), not at the back or at the top of the head.",
        ),
    ]

    if parts_tris:
        figures.append(
            (
                "Parts to print",
                figure_parts(parts_tris, rng),
                "The generated parts, shown with the top of the head up (for the top "
                "parts of a four-part headcase: with the face up). The carved "
                "side shows the imprint of the head and the removed customizations; "
                "the outside is the surface that touches the head coil.",
            )
        )

    # --- interactive 3D views (never stop the report)
    viewers = {}
    if interactive:

        def head_colors(verts):
            index = fit_tree.query(verts, workers=-1)[1]
            return wall_colors(wall[index], poke[index])

        try:
            dec_jobs = [
                ("head", head_tris, VIEWER_TRIANGLES["head"]),
                ("case", case_tris, VIEWER_TRIANGLES["case"]),
            ]
            if custom_tris is not None:
                dec_jobs.append(
                    ("custom", custom_tris, VIEWER_TRIANGLES["customizations"])
                )
            for pname, ptris in parts_tris.items():
                dec_jobs.append((("part", pname), ptris, VIEWER_TRIANGLES["part"]))

            n_dec_workers = min(len(dec_jobs), os.cpu_count() or 1, 4)
            if n_dec_workers > 1:
                with ThreadPoolExecutor(max_workers=n_dec_workers) as pool:
                    dec_out = dict(
                        pool.map(
                            lambda item: (item[0], decimate(item[1], item[2])),
                            dec_jobs,
                        )
                    )
            else:
                dec_out = {
                    key: decimate(tris, target) for key, tris, target in dec_jobs
                }

            head_mesh = dec_out["head"]
            viewers["scene"] = scene_viewer_html(
                head_mesh,
                case_tris,
                custom_tris,
                center,
                head_colors,
                _case_mesh=dec_out["case"],
                _custom_mesh=dec_out.get("custom"),
            )
            if parts_tris:
                case_verts = case_tris.reshape(-1, 3)
                case_verts = case_verts[np.all(np.isfinite(case_verts), axis=1)]
                case_bounds = (case_verts.min(0), case_verts.max(0))
                part_meshes = {
                    pname: dec_out[("part", pname)] for pname in parts_tris
                }
                viewers["parts"], viewers["assembled"] = parts_viewer_html(
                    parts_tris,
                    rng,
                    head=_decimate_indexed(
                        *head_mesh, VIEWER_TRIANGLES["head_with_parts"]
                    ),
                    center=center,
                    case_bounds=case_bounds,
                    _part_meshes=part_meshes,
                )
        except Exception as e:
            print("Cannot add the 3D views to the report: {!r}".format(e), file=sys.stderr)
            viewers = {}

    # --- html
    def esc(value):
        return html.escape(str(value))

    out = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"]
    out.append("<title>Headcase QC report</title><style>{}</style></head>".format(CSS))
    out.append("<body><main><h1>Headcase QC report</h1>")
    out.append(
        "<p class='sub'>{} &middot; {}</p>".format(
            esc(os.path.basename(str((params or {}).get("output") or scanfile))),
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        )
    )
    if warnings:
        items = "".join("<li>{}</li>".format(esc(w)) for w in warnings)
        out.append(
            "<div class='banner check'><strong>&#9888; Check before printing"
            "</strong><ul>{}</ul></div>".format(items)
        )
    else:
        out.append(
            "<div class='banner ok'><strong>&#10003; No problems detected</strong>"
            "<br>The automatic checks passed. Please still look at the images below "
            "before printing.</div>"
        )

    rows = []
    if measures is not None:
        rows += [
            ("Head circumference", "{:.0f} mm".format(measures["circumference"])),
            ("Head breadth (left-right)", "{:.0f} mm".format(measures["breadth"])),
            ("Head length (back-front)", "{:.0f} mm".format(measures["length"])),
        ]
    rows += [
        ("Head surface inside the headcase", "{:.0f}%".format(100 * covered_fraction)),
        ("Head sticking out at the back", "{:.1f} cm²".format(poke_area / 100)),
        (
            "Thinnest wall behind the head",
            "-" if thinnest is None else "{:.1f} mm".format(thinnest),
        ),
    ]
    if alignment is not None:
        if "inlier_fraction" in alignment and "untrimmed_score" in alignment:
            score_text = (
                "{:.2f} ({:.0f}% head inliers; all vertices: {:.2f}; "
                "flagged above {:g})".format(
                    alignment["final_score"],
                    100 * alignment["inlier_fraction"],
                    alignment["untrimmed_score"],
                    alignment["suspect_threshold"],
                )
            )
        else:
            score_text = "{:.2f} (flagged above {:g})".format(
                alignment["final_score"], alignment["suspect_threshold"]
            )
        rows.append(("Alignment score (lower is better)", score_text))
        if alignment.get("selected_start") is not None:
            rows.append(
                (
                    "Alignment start",
                    "{} (of {})".format(
                        esc(alignment.get("selected_start")),
                        esc(alignment.get("n_starts")),
                    ),
                )
            )
    else:
        rows.append(("Alignment score", "not available (alignment was not run)"))
    out.append("<h2>Checks</h2>" + _table(rows))
    out.append(
        "<p class='note'>The head size is measured on the head model at the level "
        "where the head is largest, and includes swim cap and hair. Compare it with "
        "a tape measure or caliper measurement of the participant: a difference of "
        "more than a few mm means that the scan has the wrong scale.</p>"
    )
    if "scene" in viewers:
        out.append("<h2>3D view</h2>" + viewers["scene"])
        out.append(
            "<p class='note'>Simplified models (at most {:,} triangles for the head), "
            "for a quick look from any side. The checks and the images below use "
            "the full models.</p>".format(VIEWER_TRIANGLES["head"])
        )

    for title, fig, note in figures:
        out.append("<h2>{}</h2>".format(esc(title)))
        out.append(
            "<img alt='{}' src='data:image/png;base64,{}'>".format(
                esc(title), _figure_to_base64(fig)
            )
        )
        if note:
            out.append("<p class='note'>{}</p>".format(esc(note)))

    if "parts" in viewers:
        out.append("<h2>Parts in 3D</h2>" + viewers["parts"])
        if viewers["assembled"]:
            note = (
                "Simplified models of the parts, put back where they were cut from "
                "the headcase (the top of the head up, the face to the front), "
                "around the head model. Use the slider to move the parts apart, and "
                "the checkboxes to hide them."
            )
        else:
            note = (
                "Simplified models of the parts, one at a time, as they will be "
                "printed (the parts could not be put back together)."
            )
        out.append("<p class='note'>{}</p>".format(esc(note)))

    if part_rows:
        out.append("<h2>Generated parts</h2><table><tr><th>Part</th>")
        out.append("<th>Triangles</th><th>Size (mm)</th></tr>")
        for name, n_tris, size in part_rows:
            out.append(
                "<tr><td>{}</td><td class='num'>{}</td><td class='num'>{}</td>"
                "</tr>".format(esc(name), n_tris, size)
            )
        out.append("</table>")

    if params:
        out.append("<h2>Parameters</h2>")
        out.append(_table([(k, esc(v)) for k, v in params.items()]))
    if alignment is not None and alignment.get("candidates"):
        out.append("<h2>Alignment starts</h2><details><summary>Scores of all the ")
        out.append("starting orientations</summary><table>")
        out.append("<tr><th>Start</th><th>Coarse score</th></tr>")
        for cand in alignment["candidates"]:
            cscore = cand["coarse_score"]
            cscore_str = "-" if cscore is None else "{:.3f}".format(cscore)
            out.append(
                "<tr><td>{}</td><td class='num'>{}</td></tr>".format(
                    esc(cand["start"]), cscore_str
                )
            )
        out.append("</table></details>")
    out.append("</main>")
    if viewers:
        out.append("<script>{}</script>".format(VIEWER_JS))
    out.append("</body></html>")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return summary
