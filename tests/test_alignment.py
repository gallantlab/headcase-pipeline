import numpy as np
import pytest

pytest.importorskip("autograd")
pytest.importorskip("cortex")
from autocase3d.fmin_autograd import (  # noqa: E402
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
        prob(np.zeros(6), model_points, gmm), -gmm.score(model_points)
    )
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
    with pytest.raises(ValueError, match="trim"):
        align_features(model_points, gmm, trim=-0.1)
    with pytest.raises(ValueError, match="trim"):
        align_features(model_points, gmm, trim=1.0)


def test_trimmed_objective_ignores_outliers(gmm, model_points):
    outliers = model_points[:150] + [30, 30, 30, 0, 0, 0]
    feats = np.vstack([model_points, outliers])
    clean = prob(np.zeros(6), model_points, gmm)
    assert prob(np.zeros(6), feats, gmm) > clean + 1
    assert prob(np.zeros(6), feats, gmm, 0.1) <= clean
    assert np.all(np.isfinite(prob_grad(np.zeros(6), feats, gmm, 0.1)))

    # When trim > 0, suspect is checked against the trimmed objective so outliers
    # do not trigger a false warning even though the untrimmed score is huge.
    _, _, info = align_features(feats, gmm, n_starts=1, trim=0.1, maxiter=5, disp=False)
    assert info["final_score"] > SUSPECT_SCORE
    assert info["final_objective"] <= SUSPECT_SCORE
    assert not info["suspect"]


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
