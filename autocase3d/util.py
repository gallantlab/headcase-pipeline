from concurrent.futures import ThreadPoolExecutor

import cortex
import numpy as np
import plyfile
import scipy.sparse as sparse
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(**_kwargs):
        return nullcontext()


_PLY_DTYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def _load_ply_fallback(ply_file):
    plydata = plyfile.PlyData.read(ply_file)
    vertex = plydata.elements[0]
    pts = np.vstack([vertex["x"], vertex["y"], vertex["z"]]).T

    face = plydata.elements[1]
    polys = np.vstack(face.data["vertex_indices"])

    return pts, polys


def load_ply(ply_file):
    """Load vertices (n, 3) and triangle indices (m, 3) from a PLY file."""
    with open(ply_file, "rb") as f:
        data = f.read()

    end_idx = data.find(b"end_header\n")
    if end_idx != -1:
        body_offset = end_idx + len(b"end_header\n")
    else:
        end_idx = data.find(b"end_header\r\n")
        if end_idx == -1:
            return _load_ply_fallback(ply_file)
        body_offset = end_idx + len(b"end_header\r\n")

    header_lines = data[:end_idx].decode("ascii", errors="ignore").splitlines()
    fmt = None
    elements = []
    for raw_line in header_lines:
        line = raw_line.strip()
        if not line or line.startswith("comment") or line == "ply":
            continue
        tokens = line.split()
        if tokens[0] == "format" and len(tokens) >= 2:
            fmt = tokens[1]
        elif tokens[0] == "element" and len(tokens) >= 3:
            elements.append((tokens[1], int(tokens[2]), []))
        elif tokens[0] == "property" and elements:
            elements[-1][2].append(tokens[1:])

    if fmt == "binary_little_endian":
        endian = "<"
    elif fmt == "binary_big_endian":
        endian = ">"
    else:
        return _load_ply_fallback(ply_file)

    if len(elements) < 2 or elements[0][0] != "vertex" or elements[1][0] != "face":
        return _load_ply_fallback(ply_file)

    _, n_verts, v_props = elements[0]
    v_fields = []
    for prop in v_props:
        if prop[0] == "list" or len(prop) != 2 or prop[0] not in _PLY_DTYPES:
            return _load_ply_fallback(ply_file)
        v_fields.append((prop[1], endian + _PLY_DTYPES[prop[0]]))
    v_dtype = np.dtype(v_fields)
    if not {"x", "y", "z"}.issubset(v_dtype.names or ()):
        return _load_ply_fallback(ply_file)

    v_bytes = n_verts * v_dtype.itemsize
    if body_offset + v_bytes > len(data):
        return _load_ply_fallback(ply_file)
    v_arr = np.frombuffer(data, dtype=v_dtype, count=n_verts, offset=body_offset)
    pts = np.column_stack([v_arr["x"], v_arr["y"], v_arr["z"]])

    _, n_faces, f_props = elements[1]
    face_offset = body_offset + v_bytes
    if (
        len(f_props) == 1
        and len(f_props[0]) == 4
        and f_props[0][0] == "list"
        and f_props[0][1] in _PLY_DTYPES
        and f_props[0][2] in _PLY_DTYPES
        and f_props[0][3] in ("vertex_indices", "vertex_index")
    ):
        cnt_dt = np.dtype(endian + _PLY_DTYPES[f_props[0][1]])
        idx_dt = np.dtype(endian + _PLY_DTYPES[f_props[0][2]])
        tri_dt = np.dtype([("n", cnt_dt), ("v", idx_dt, (3,))])
        f_bytes = n_faces * tri_dt.itemsize
        if face_offset + f_bytes <= len(data):
            if len(elements) > 2 or face_offset + f_bytes == len(data):
                f_arr = np.frombuffer(
                    data, dtype=tri_dt, count=n_faces, offset=face_offset
                )
                if n_faces == 0 or np.all(f_arr["n"] == 3):
                    return pts, np.array(f_arr["v"], copy=True)

    return _load_ply_fallback(ply_file)


def _prepare_amg_and_clusters(pts_d, W_csr, max_cluster_size=16, strong_thresh=3.0):
    """Precompute coarse voxel aggregation and strong-sliver clusters for 2-level Schwarz PCG."""
    npt = len(pts_d)
    # 3.5 mm spatial voxel coarse grid (~10k-15k coarse aggregates on a head mesh)
    span = np.ptp(pts_d, axis=0)
    voxel_mm = max(3.5, float(np.max(span)) / 120.0)
    vox = np.floor((pts_d - pts_d.min(axis=0)) / voxel_mm).astype(np.int64)
    vkey = vox[:, 0] * 1000000 + vox[:, 1] * 1000 + vox[:, 2]
    _, agg = np.unique(vkey, return_inverse=True)
    agg = agg.ravel()
    n_agg = int(agg.max()) + 1
    P = sparse.coo_matrix(
        (np.ones(npt, dtype=np.float64), (np.arange(npt), agg)),
        shape=(npt, n_agg),
    ).tocsr()
    PT = P.T.tocsr()

    # Cluster tightly coupled marching-cubes sliver vertices via |W_ij| > strong_thresh
    W_coo = W_csr.tocoo()
    strong = (W_coo.row < W_coo.col) & (np.abs(W_coo.data) > strong_thresh)
    if not np.any(strong):
        return dict(
            agg=agg,
            n_agg=n_agg,
            P=P,
            PT=PT,
            single_idx=np.arange(npt, dtype=np.intp),
            cluster_W={},
        )

    _, cl_labels = connected_components(
        sparse.coo_matrix(
            (np.ones(int(strong.sum()), dtype=np.int8), (W_coo.row[strong], W_coo.col[strong])),
            shape=(npt, npt),
        ),
        directed=False,
    )
    cl_counts = np.bincount(cl_labels)
    v_sizes = cl_counts[cl_labels]
    single_mask = (v_sizes == 1) | (v_sizes > max_cluster_size)
    single_idx = np.flatnonzero(single_mask)

    order_cl = np.argsort(cl_labels)
    cl_sorted = cl_labels[order_cl]
    splits = np.flatnonzero(np.diff(cl_sorted)) + 1
    starts = np.concatenate([[0], splits])
    c_ids_at_starts = cl_sorted[starts]
    sizes_at_starts = cl_counts[c_ids_at_starts]

    # Map each vertex in a cluster of size 2..max_cluster_size to (size k, group m, local slot a)
    vert_group = np.full(npt, -1, dtype=np.intp)
    vert_slot = np.zeros(npt, dtype=np.intp)
    cluster_W = {}
    for k in range(2, max_cluster_size + 1):
        gk = starts[sizes_at_starts == k]
        if len(gk) == 0:
            continue
        idx_k = order_cl[gk[:, None] + np.arange(k)[None, :]]  # (M_k, k)
        m_ids = np.repeat(np.arange(len(gk), dtype=np.intp), k)
        s_ids = np.tile(np.arange(k, dtype=np.intp), len(gk))
        vert_group[idx_k.ravel()] = m_ids
        vert_slot[idx_k.ravel()] = s_ids
        cluster_W[k] = [idx_k, np.zeros((len(gk), k, k), dtype=np.float64)]

    # Populate off-diagonal W blocks in one vectorized pass over W_coo
    same_cl = (
        (W_coo.row != W_coo.col)
        & (~single_mask[W_coo.row])
        & (cl_labels[W_coo.row] == cl_labels[W_coo.col])
    )
    if np.any(same_cl):
        er = W_coo.row[same_cl]
        ec = W_coo.col[same_cl]
        ew = W_coo.data[same_cl]
        ek = v_sizes[er]
        for k, (_, blk_w) in cluster_W.items():
            mk = ek == k
            if np.any(mk):
                blk_w[vert_group[er[mk]], vert_slot[er[mk]], vert_slot[ec[mk]]] = ew[mk]

    return dict(
        agg=agg,
        n_agg=n_agg,
        P=P,
        PT=PT,
        single_idx=single_idx,
        cluster_W=cluster_W,
    )


def _build_smoother_csr(npt, diag_A, sm, prep):
    """Build CSR explicit block-Jacobi inverse matrix M_inv for smoothing factor `sm`."""
    single_idx = prep["single_idx"]
    row_parts = [single_idx]
    col_parts = [single_idx]
    val_parts = [1.0 / np.maximum(diag_A[single_idx], 1e-30)]

    for k, (idx_k, blk_w) in prep["cluster_W"].items():
        blk_a = -sm * blk_w
        ar = np.arange(k)
        blk_a[:, ar, ar] = diag_A[idx_k]
        try:
            binv = np.linalg.inv(blk_a)
        except np.linalg.LinAlgError:
            binv = np.linalg.pinv(blk_a)
        rows = np.broadcast_to(idx_k[:, :, None], binv.shape).ravel()
        cols = np.broadcast_to(idx_k[:, None, :], binv.shape).ravel()
        row_parts.append(rows)
        col_parts.append(cols)
        val_parts.append(binv.ravel())

    return sparse.coo_matrix(
        (np.concatenate(val_parts), (np.concatenate(row_parts), np.concatenate(col_parts))),
        shape=(npt, npt),
    ).tocsr()


def _solve_smooth_factor(sm, curv, D, V_diag, Stiff, prep, iterations=3, rtol=3e-6):
    """Solve (diag(D) + sm * Stiff) u_t = D * u_{t-1} for `iterations` steps."""
    if sm == 0.0:
        return curv.copy()

    npt = len(D)
    A = sparse.diags(D, 0, shape=(npt, npt), format="csr") + sm * Stiff
    col_sums = np.asarray(A.sum(axis=0)).ravel()
    goodrows = np.flatnonzero(col_sums != 0)

    # Small meshes or meshes with isolated zero-mass rows use direct LU
    if len(goodrows) <= 10000 or len(goodrows) != npt or prep is None:
        A_sub = A if len(goodrows) == npt else A[goodrows][:, goodrows]
        lu = spla.splu(A_sub.tocsc())
        u = curv[goodrows].copy()
        D_sub = D[goodrows]
        for _ in range(iterations):
            u = lu.solve(D_sub * u)
        if len(goodrows) == npt:
            return u
        out = np.zeros_like(curv)
        out[goodrows] = u
        return out

    diag_A = D + sm * V_diag
    if not np.all(diag_A > 0):
        lu = spla.splu(A.tocsc())
        u = curv.copy()
        for _ in range(iterations):
            u = lu.solve(D * u)
        return u

    M_inv = _build_smoother_csr(npt, diag_A, sm, prep)
    Ac = (prep["PT"] @ (A @ prep["P"])).tocsc()
    lu_c = spla.splu(Ac)
    agg = prep["agg"]
    n_agg = prep["n_agg"]

    u = curv.copy()
    lu_fallback = None
    for _ in range(iterations):
        b = D * u
        b_norm = float(np.linalg.norm(b))
        if b_norm == 0.0:
            u = np.zeros_like(u)
            continue
        tol = rtol * b_norm
        r = b - A.dot(u)
        if float(np.linalg.norm(r)) <= tol:
            continue

        z = M_inv.dot(r) + lu_c.solve(np.bincount(agg, weights=r, minlength=n_agg))[agg]
        p = z.copy()
        rz = float(np.dot(r, z))
        converged = False
        if rz > 0.0 and np.isfinite(rz):
            for k_it in range(400):
                Ap = A.dot(p)
                pAp = float(np.dot(p, Ap))
                if not (pAp > 0.0 and np.isfinite(pAp)):
                    break
                alpha = rz / pAp
                u += alpha * p
                r -= alpha * Ap
                if k_it % 3 == 2 and float(np.linalg.norm(r)) <= tol:
                    converged = True
                    break
                z = (
                    M_inv.dot(r)
                    + lu_c.solve(np.bincount(agg, weights=r, minlength=n_agg))[agg]
                )
                rz_new = float(np.dot(r, z))
                if not (rz_new >= 0.0 and np.isfinite(rz_new)):
                    break
                if rz_new == 0.0:
                    converged = float(np.linalg.norm(r)) <= tol
                    break
                p *= rz_new / rz
                p += z
                rz = rz_new
            if not converged and float(np.linalg.norm(r)) <= tol:
                converged = True

        if not converged:
            if lu_fallback is None:
                lu_fallback = spla.splu(A.tocsc())
            u = lu_fallback.solve(b)

    return u


def get_features(pts, polys, smooths=[5, 20, 200]):
    pts_d = np.asarray(pts, dtype=np.float64)
    polys_i = np.asarray(polys, dtype=np.intp)
    npt = len(pts_d)

    p0 = pts_d[polys_i[:, 0]]
    p1 = pts_d[polys_i[:, 1]]
    p2 = pts_d[polys_i[:, 2]]
    e10 = p1 - p0
    e20 = p2 - p0
    e21 = p2 - p1

    nnfnorms = np.cross(e10, e20)
    dbl_area = np.linalg.norm(nnfnorms, axis=1)
    face_areas = 0.5 * dbl_area
    with np.errstate(divide="ignore", invalid="ignore"):
        fnorms = np.nan_to_num(nnfnorms / dbl_area[:, None])

    vnorms = np.zeros((npt, 3), dtype=np.float64)
    deg = np.zeros(npt, dtype=np.float64)
    for c in range(3):
        idx = polys_i[:, c]
        deg += np.bincount(idx, minlength=npt)
        for j in range(3):
            vnorms[:, j] += np.bincount(idx, weights=fnorms[:, j], minlength=npt)
    with np.errstate(divide="ignore", invalid="ignore"):
        nnvnorms = np.nan_to_num(vnorms / deg[:, None])
        vertex_normals = nnvnorms / np.linalg.norm(nnvnorms, axis=1, keepdims=True)

    D = np.zeros(npt, dtype=np.float64)
    for c in range(3):
        D += np.bincount(polys_i[:, c], weights=face_areas, minlength=npt)
    D /= 3.0

    with np.errstate(divide="ignore", invalid="ignore"):
        c1 = np.einsum("ij,ij->i", e10, e20) / dbl_area
        c2 = -np.einsum("ij,ij->i", e21, e10) / dbl_area
        c3 = np.einsum("ij,ij->i", e20, e21) / dbl_area
    c1 = np.where(np.isfinite(c1), 0.5 * c1, 0.0)
    c2 = np.where(np.isfinite(c2), 0.5 * c2, 0.0)
    c3 = np.where(np.isfinite(c3), 0.5 * c3, 0.0)

    i0, i1, i2 = polys_i[:, 0], polys_i[:, 1], polys_i[:, 2]
    rows = np.concatenate([i1, i2, i2, i0, i0, i1])
    cols = np.concatenate([i2, i1, i0, i2, i1, i0])
    vals = np.concatenate([c1, c1, c2, c2, c3, c3])
    W = sparse.coo_matrix((vals, (rows, cols)), shape=(npt, npt)).tocsr()
    V_diag = np.asarray(W.sum(axis=0)).ravel()

    with np.errstate(divide="ignore", invalid="ignore"):
        L_pts = (V_diag[:, None] * pts_d - W.dot(pts_d)) / D[:, None]
        curv = np.nan_to_num(np.einsum("ij,ij->i", L_pts, vertex_normals))

    Stiff = sparse.diags(V_diag, 0, shape=(npt, npt), format="csr") - W
    prep = None
    if npt > 10000 and np.all(D > 0):
        prep = _prepare_amg_and_clusters(pts_d, W)

    with threadpool_limits(limits=1, user_api="blas"):
        if len(smooths) > 1 and prep is not None:
            with ThreadPoolExecutor(max_workers=min(3, len(smooths))) as pool:
                sm_list = list(
                    pool.map(
                        lambda sm: _solve_smooth_factor(
                            sm, curv, D, V_diag, Stiff, prep
                        ),
                        smooths,
                    )
                )
        else:
            sm_list = [
                _solve_smooth_factor(sm, curv, D, V_diag, Stiff, prep)
                for sm in smooths
            ]

    sm_curvs = np.vstack(sm_list)
    return np.hstack([pts, sm_curvs.T]), polys


def get_ply_features(ply_file, smooths=[5, 20, 200]):
    pts, polys = load_ply(ply_file)
    return get_features(pts, polys, smooths)


def get_stl_features(stl_file, smooths=[5, 20, 200]):
    pts, polys = cortex.formats.read_stl(stl_file)
    return get_features(pts, polys, smooths)


def save_stl_features(stl_file, feature_file, smooths=[5, 20, 200]):
    feats, polys = get_stl_features(stl_file, smooths)
    np.savez(feature_file, features=feats)