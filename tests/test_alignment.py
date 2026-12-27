import numpy as np
import pytest

pytest.importorskip("autograd")
pytest.importorskip("cortex")
from autocase3d.fmin_autograd import (  # noqa: E402
    MIN_INLIER_FRACTION,
    SUSPECT_SCORE,
    _load_gmm_model,
    _point_log_likelihood,
    align_features,
    cube_rotations,
    prob,
    prob_grad,
    rot3,
    rot_trans,
)
from conftest import icosphere  # noqa: E402


@pytest.fixture(scope="module")
def gmm():
    return _load_gmm_model()[0]


@pytest.fixture(scope="module")
def model_points(gmm):
    """Points sampled from the head model: by construction perfectly aligned."""
    gmm.random_state = 0
    return gmm.sample(1500)[0]


def test_cube_rotations():
    rotations = cube_rotations()
    assert len(rotations) == 24
    np.testing.assert_array_equal(rotations[0], np.eye(3))
    for rmat in rotations:
        np.testing.assert_allclose(rmat @ rmat.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(rmat), 1)


def test_objective_matches_sklearn(gmm, model_points):
    np.testing.assert_allclose(
        prob(np.zeros(6), model_points, gmm, outlier_rejection=False),
        -gmm.score(model_points),
    )
    # With the background mixture active, clean head points give nearly the same score
    assert prob(np.zeros(6), model_points, gmm) <= -gmm.score(model_points)
    # batched log-likelihood matches single-batch evaluation
    np.testing.assert_allclose(
        _point_log_likelihood(model_points, gmm, batch_size=200),
        _point_log_likelihood(model_points, gmm, batch_size=10000),
    )
    # points very far from the model give a finite score and gradient
    far = model_points + [1000, 0, 0, 0, 0, 0]
    assert np.isfinite(prob(np.zeros(6), far, gmm))
    assert np.all(np.isfinite(prob_grad(np.zeros(6), far, gmm)))


def test_align_features_parameter_validation(gmm, model_points):
    with pytest.raises(ValueError, match="n_starts"):
        align_features(model_points, gmm, n_starts=0)
    with pytest.raises(ValueError, match="n_starts"):
        align_features(model_points, gmm, n_starts=26)


def test_automatic_outlier_rejection(gmm, model_points):
    # Append 25% severe spatial outliers (simulating shoulders / scanning debris) to a
    # misaligned head and verify alignment still recovers < 2 mm without manual tuning.
    outliers = model_points[:500] + [10, -12, 8, 0, 0, 0]
    clean_plus_outliers = np.vstack([model_points, outliers])
    moved = _misalign(clean_plus_outliers, (0.12, -0.08, 0.1), (0.25, -0.2, 0.15))

    rmat, trans, info = align_features(moved, gmm, n_starts=1, disp=False)
    assert _error_mm(model_points, moved[: len(model_points)], rmat, trans) < 2
    assert info["untrimmed_score"] > SUSPECT_SCORE
    assert info["final_score"] <= SUSPECT_SCORE
    assert 0.65 < info["inlier_fraction"] < 0.85
    assert not info["suspect"]

    # If the vast majority of points fail to fit the head model, suspect is raised via
    # MIN_INLIER_FRACTION even if the few remaining inliers score below SUSPECT_SCORE.
    mostly_outliers = np.vstack([model_points[:100], model_points[:900] + [15, 15, 15, 0, 0, 0]])
    _, _, bad_info = align_features(mostly_outliers, gmm, n_starts=1, maxiter=5, disp=False)
    assert bad_info["inlier_fraction"] < MIN_INLIER_FRACTION
    assert bad_info["suspect"]


def _misalign(points, angles, trans):
    out = points.copy()
    out[:, :3] = points[:, :3] @ np.array(rot3(*angles)) + trans
    return out


def _error_mm(points, moved, rmat, trans):
    # spatial coordinates are stored in units of 50 mm
    diff = moved[:, :3] @ rmat + trans - points[:, :3]
    return 50 * np.sqrt((diff**2).sum(1).mean())


def test_single_start_small_misalignment(gmm, model_points):
    moved = _misalign(model_points, (0.1, 0.05, -0.1), (0.2, -0.1, 0.1))
    rmat, trans, info = align_features(moved, gmm, n_starts=1, disp=False)
    assert _error_mm(model_points, moved, rmat, trans) < 2
    assert not info["suspect"]
    assert info["selected_start"] == "identity"

    # Refinement with fine_points subsampling still aligns accurately and scores all points
    rmat_sub, trans_sub, info_sub = align_features(
        moved, gmm, n_starts=1, fine_points=400, disp=False
    )
    assert _error_mm(model_points, moved, rmat_sub, trans_sub) < 3
    assert not info_sub["suspect"]


def test_multi_start_recovers_flipped_head(gmm, model_points):
    # head model turned upside down
    moved = _misalign(model_points, (np.pi, 0.1, 0.0), (0.3, -0.2, 0.4))

    rmat, trans, info = align_features(moved, gmm, n_starts=1, disp=False)
    assert _error_mm(model_points, moved, rmat, trans) > 50
    assert info["suspect"] and info["final_score"] > SUSPECT_SCORE

    rmat, trans, info = align_features(
        moved, gmm, n_starts=25, coarse_points=500, verbose=False, disp=False
    )
    assert _error_mm(model_points, moved, rmat, trans) < 2
    assert not info["suspect"]
    assert len(info["candidates"]) == 25
    # Composed opt_params in info reproduces the full multi-start transformation
    composed = np.array(info["opt_params"])
    np.testing.assert_allclose(
        rot_trans(moved[:, :3], composed[:3], composed[3:]),
        moved[:, :3] @ rmat + trans,
        atol=1e-6,
    )


def test_fit_xfm_autograd_matrix(tmp_path):
    """The stored 4x4 matrix and legacy opt_params both map input onto aligned vertices."""
    plyfile = pytest.importorskip("plyfile")
    from autocase3d import squash_features, unsquash_xyz
    from autocase3d.fmin_autograd import fit_xfm_autograd
    from autocase3d.util import get_ply_features

    tris = icosphere(3) * [75, -115, -95] + [40, -30, 20]
    pts, polys = np.unique(tris.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    polys = polys.reshape(-1, 3)
    vertex = np.array([tuple(p) for p in pts], dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    face = np.empty(len(polys), dtype=[("vertex_indices", "i4", (3,))])
    face["vertex_indices"] = polys
    path = str(tmp_path / "head.ply")
    plyfile.PlyData(
        [plyfile.PlyElement.describe(vertex, "vertex"), plyfile.PlyElement.describe(face, "face")]
    ).write(path)

    new_pts, new_polys, info = fit_xfm_autograd(
        path, n_starts=25, coarse_maxiter=5, return_info=True, maxiter=5, disp=False,
        verbose=False,
    )
    matrix = np.array(info["matrix"])
    expected = np.c_[pts, np.ones(len(pts))] @ matrix.T
    np.testing.assert_allclose(new_pts, expected[:, :3], atol=1e-3)
    np.testing.assert_allclose(matrix[:3, :3] @ matrix[:3, :3].T, np.eye(3), atol=1e-8)
    np.testing.assert_array_equal(new_polys, polys)
    assert {"init_score", "final_score", "suspect", "selected_start"} <= set(info)

    # Legacy return_info=False returns composed opt_params matching the aligned vertices
    pts_legacy, _, opt_params = fit_xfm_autograd(
        path, n_starts=25, coarse_maxiter=5, return_info=False, maxiter=5, disp=False,
        verbose=False,
    )
    _, means, stds = _load_gmm_model()
    sq_feats = squash_features(get_ply_features(path)[0], means, stds)
    from_params = unsquash_xyz(
        rot_trans(sq_feats[:, :3], opt_params[:3], opt_params[3:]), means, stds
    )
    np.testing.assert_allclose(pts_legacy, from_params, atol=1e-3)


def test_analytic_objective_and_gradient_match_autograd(gmm, model_points):
    """Analytical 22-monomial objective and gradient match Autograd reference."""
    from autocase3d.fmin_autograd import (
        _autograd_prob,
        _autograd_prob_grad,
        _build_phi22,
        _CachedObjective,
        _get_prepared_gmm,
    )

    rng = np.random.RandomState(42)
    outliers = model_points[:300] + [14.0, -18.0, 9.0, 0.4, -0.3, 0.2]
    feats = np.vstack([model_points, outliers])
    pgmm = _get_prepared_gmm(gmm)
    phi, x_norm2 = _build_phi22(feats[:, :3], feats[:, 3:])
    c_const = pgmm.curvature_const(feats[:, 3:])

    for outlier_rejection in (True, False):
        cached = _CachedObjective(
            phi, x_norm2, c_const, pgmm, outlier_rejection=outlier_rejection
        )
        for _ in range(5):
            params = rng.uniform(-1.5, 1.5, size=6)
            v_ref = float(_autograd_prob(params, feats, gmm, outlier_rejection))
            g_ref = np.asarray(
                _autograd_prob_grad(params, feats, gmm, outlier_rejection), dtype=float
            )
            np.testing.assert_allclose(
                prob(params, feats, gmm, outlier_rejection), v_ref, rtol=1e-11, atol=1e-11
            )
            np.testing.assert_allclose(
                prob_grad(params, feats, gmm, outlier_rejection),
                g_ref,
                rtol=1e-10,
                atol=1e-10,
            )
            # Verify jac-before-fun and fun-before-jac memoization paths
            np.testing.assert_allclose(cached.jac(params), g_ref, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(cached.fun(params), v_ref, rtol=1e-11, atol=1e-11)

    # Mutating only interior GMM entries (keeping shape and endpoints unchanged) must not
    # collide in _GMM_CACHE
    import copy

    gmm_edited = copy.deepcopy(gmm)
    gmm_edited.means_[5] += 0.35
    gmm_edited.weights_[1:-1] = gmm_edited.weights_[1:-1][::-1]
    _ = prob(np.zeros(6), model_points, gmm)
    np.testing.assert_allclose(
        prob(np.zeros(6), model_points, gmm_edited),
        float(_autograd_prob(np.zeros(6), model_points, gmm_edited, True)),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        prob_grad(np.zeros(6), model_points, gmm_edited),
        np.asarray(_autograd_prob_grad(np.zeros(6), model_points, gmm_edited, True)),
        rtol=1e-11,
        atol=1e-11,
    )


def test_load_ply_and_get_features_match_pycortex(tmp_path):
    """Fast binary PLY reader and 2-level Schwarz AMG smoothing match plyfile/pycortex."""
    plyfile = pytest.importorskip("plyfile")
    from cortex.polyutils import Surface

    from autocase3d.util import _load_ply_fallback, get_features, load_ply

    # Subdivision 5 icosphere has 10,242 vertices (> 10,000), exercising the AMG PCG path
    tris = icosphere(5) * [76.0, 110.0, 94.0] + [5.0, -10.0, 3.0]
    pts, inv = np.unique(tris.reshape(-1, 3).round(6), axis=0, return_inverse=True)
    polys = inv.reshape(-1, 3).astype(np.int32)
    assert len(pts) > 10000

    vertex = np.empty(
        len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4")]
    )
    vertex["x"], vertex["y"], vertex["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    vertex["nx"] = 1.0
    face = np.empty(len(polys), dtype=[("vertex_indices", "i4", (3,))])
    face["vertex_indices"] = polys

    for name, text in (("bin_le.ply", False), ("ascii.ply", True)):
        p = str(tmp_path / name)
        plyfile.PlyData(
            [
                plyfile.PlyElement.describe(vertex, "vertex"),
                plyfile.PlyElement.describe(face, "face"),
            ],
            text=text,
        ).write(p)
        pts_fast, polys_fast = load_ply(p)
        pts_ref, polys_ref = _load_ply_fallback(p)
        np.testing.assert_array_equal(pts_fast, pts_ref)
        np.testing.assert_array_equal(polys_fast, polys_ref)

    feats, out_polys = get_features(pts, polys, smooths=[5, 20, 200])
    np.testing.assert_array_equal(out_polys, polys)
    surf = Surface(pts, polys)
    curv = surf.mean_curvature()
    ref_sm = np.column_stack(
        [surf.smooth(curv, factor=sm, iterations=3) for sm in (5, 20, 200)]
    )
    np.testing.assert_allclose(feats[:, :3], pts)
    np.testing.assert_allclose(feats[:, 3:], ref_sm, rtol=1e-4, atol=1e-4)

