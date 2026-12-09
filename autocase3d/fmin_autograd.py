import os
import sys

import autograd.numpy as np
import numpy as onp
import scipy.optimize
import scipy.special
from autograd import elementwise_grad
from autograd.numpy import cos, sin
from autograd.scipy.special import logsumexp
from autograd.tracer import getval
from sklearn.mixture import GaussianMixture

from . import squash_features
from .util import get_ply_features


def rot3(ph, th, ps):
    return np.array(
        [
            [
                cos(th) * cos(ps),
                -cos(ph) * sin(ps) + sin(ph) * sin(th) * cos(ps),
                sin(ph) * sin(ps) + cos(ph) * sin(th) * cos(ps),
            ],
            [
                cos(th) * sin(ps),
                cos(ph) * cos(ps) + sin(ph) * sin(th) * sin(ps),
                -sin(ph) * cos(ps) + cos(ph) * sin(th) * sin(ps),
            ],
            [-sin(th), sin(ph) * cos(th), cos(ph) * cos(th)],
        ]
    )


def rot_trans(xyz, rots, trans):
    rmat = rot3(rots[0], rots[1], rots[2])
    return np.dot(xyz, rmat) + trans


def _euler_from_rot3(rmat):
    """Recover Euler angles (ph, th, ps) such that ``rot3(ph, th, ps) == rmat``."""
    rmat = onp.asarray(rmat, dtype=float)
    sin_th = float(onp.clip(-rmat[2, 0], -1.0, 1.0))
    th = float(onp.arcsin(sin_th))
    if abs(sin_th) < 1.0 - 1e-12:
        ph = float(onp.arctan2(rmat[2, 1], rmat[2, 2]))
        ps = float(onp.arctan2(rmat[1, 0], rmat[0, 0]))
    else:
        ps = 0.0
        ph = float(onp.arctan2(-rmat[1, 2], rmat[1, 1]))
    return onp.array([ph, th, ps])


def prob(params, new_feats, the_gmm, trim=0.0):
    """Negative mean log-likelihood of the transformed features under the GMM.

    Parameters
    ----------
    params : array, shape (6,)
        Three rotation angles followed by three translations.
    new_feats : array, shape (n_points, 6)
        Squashed features (xyz + smoothed curvatures).
    the_gmm : sklearn.mixture.GaussianMixture
    trim : float in [0, 1)
        Fraction of the worst-fitting points that are ignored. With trim > 0 the
        points that the model cannot explain (e.g., shoulders or scanning debris)
        do not pull on the solution.
    """
    rmat = rot3(params[0], params[1], params[2])
    xfm_xyz = np.dot(new_feats[:, :3], rmat) + params[3:]
    xfm_feats = np.concatenate([xfm_xyz, new_feats[:, 3:]], axis=1)
    log_prob = _estimate_log_gaussian_prob(
        xfm_feats, the_gmm.means_, the_gmm.precisions_cholesky_
    )
    # logsumexp instead of log(sum(exp)) so that points far away from every
    # component give a large finite penalty instead of inf/nan
    log_lik = logsumexp(log_prob + np.log(the_gmm.weights_)[None, :], axis=1)
    if trim > 0:
        n_keep = max(1, int(onp.ceil((1.0 - trim) * log_lik.shape[0])))
        keep = onp.argsort(getval(log_lik))[-n_keep:]
        log_lik = log_lik[keep]
    return -np.mean(log_lik)


prob_grad = elementwise_grad(prob)


def _estimate_log_gaussian_prob(X, means, precisions_chol):
    """Estimate the log Gaussian probability (full covariance matrices).

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
    means : array-like, shape (n_components, n_features)
    precisions_chol : array-like, shape (n_components, n_features, n_features)
        Cholesky decompositions of the precision matrices.

    Returns
    -------
    log_prob : array, shape (n_samples, n_components)
    """
    n_components, n_features = means.shape
    # det(precision_chol) is half of det(precision)
    log_det = np.sum(
        np.log(precisions_chol.reshape(n_components, -1)[:, :: n_features + 1]), 1
    )
    # all components at once: y[n, k, :] = (X[n] - means[k]) @ precisions_chol[k]
    stacked_chol = np.transpose(precisions_chol, (1, 0, 2)).reshape(n_features, -1)
    mu_chol = np.einsum("kf,kfg->kg", means, precisions_chol).reshape(1, -1)
    y = (np.dot(X, stacked_chol) - mu_chol).reshape(-1, n_components, n_features)
    return (
        -0.5 * (n_features * np.log(2 * np.pi) + np.sum(np.square(y), axis=2))
        + log_det[None, :]
    )


def _load_gmm_model():
    """Load GMM model by loading the parameters and instantiating a GMM object."""
    here = os.path.dirname(os.path.abspath(__file__))
    model_file = os.path.join(here, "gmm_params.npz")
    params = np.load(model_file)
    means, stds = params["means"], params["stds"]
    gmm = GaussianMixture()
    for key, param in params.items():
        if "gmm" in key:
            attr = key.replace("gmm_", "")
            setattr(gmm, attr, param)
    return gmm, means, stds


# Final scores above this value are flagged as suspicious. This is the same
# heuristic value that was already used to flag a "wildly mis-aligned" input; it has
# not been calibrated on a large set of scans.
SUSPECT_SCORE = 6.0


def cube_rotations():
    """Return the 24 proper rotations that map the coordinate axes onto themselves."""
    rotations = []
    quarter_turns = [0, onp.pi / 2, onp.pi, 3 * onp.pi / 2]
    for ph in quarter_turns:
        for th in quarter_turns:
            for ps in quarter_turns:
                rmat = onp.round(onp.array(rot3(ph, th, ps)))
                if not any(onp.array_equal(rmat, r) for r in rotations):
                    rotations.append(rmat)
    # put the identity first
    rotations.sort(key=lambda r: not onp.array_equal(r, onp.eye(3)))
    return rotations


def _starting_poses(xyz, gmm, n_starts):
    """Starting poses (name, rotation, translation) such that start = xyz @ R + t.

    The first pose is always the identity (the only start used by the original
    pipeline). The other poses center the scan on the model and rotate it by one of
    the 24 axis-aligned rotations, to recover from scans that are upside down,
    flipped front-back, etc.
    """
    poses = [("identity", onp.eye(3), onp.zeros(3))]
    if n_starts <= 1:
        return poses
    scan_center = onp.median(xyz, axis=0)
    model_center = onp.dot(gmm.weights_, gmm.means_[:, :3])
    for ii, rmat in enumerate(cube_rotations()[: n_starts - 1]):
        trans = model_center - onp.dot(scan_center, rmat)
        poses.append(("centered+rotation{:02d}".format(ii), rmat, trans))
    return poses


def _point_log_likelihood(feats, gmm, batch_size=10000):
    """Per-point log-likelihood under the GMM, computed in batches to bound memory."""
    feats = onp.asarray(feats, dtype=float)
    log_weights = onp.log(gmm.weights_)[None, :]
    parts = []
    for start in range(0, len(feats), batch_size):
        log_prob = _estimate_log_gaussian_prob(
            feats[start : start + batch_size], gmm.means_, gmm.precisions_cholesky_
        )
        parts.append(scipy.special.logsumexp(log_prob + log_weights, axis=1))
    return onp.concatenate(parts) if parts else onp.empty(0)


def _score_features(feats, gmm, trim=0.0):
    """Return (untrimmed_score, trimmed_objective) over all points in bounded memory."""
    log_lik = _point_log_likelihood(feats, gmm)
    full_score = float(-onp.mean(log_lik))
    if trim > 0:
        n_keep = max(1, int(onp.ceil((1.0 - trim) * len(log_lik))))
        keep_lik = onp.partition(log_lik, len(log_lik) - n_keep)[-n_keep:]
        trimmed = float(-onp.mean(keep_lik))
    else:
        trimmed = full_score
    return full_score, trimmed


def align_features(
    sq_features,
    gmm,
    n_starts=25,
    trim=0.0,
    coarse_points=1500,
    coarse_maxiter=40,
    fine_points=20000,
    seed=0,
    verbose=True,
    **fmin_kwargs
):
    """Find the rigid transformation that best aligns squashed features to the GMM.

    A coarse optimization is run from each starting pose on a random subset of the
    points. The pose with the best score is then refined on up to `fine_points`
    randomly sampled vertices (bounding Autograd's memory usage on dense meshes),
    and final scores are evaluated over all points in batches.

    Returns
    -------
    rmat : array, shape (3, 3)
    trans : array, shape (3,)
        Such that ``aligned_xyz = xyz @ rmat + trans`` (in squashed coordinates).
    info : dict
        Scores and details on each starting pose.
    """
    if not 1 <= n_starts <= 25:
        raise ValueError("n_starts must be between 1 and 25, got {!r}".format(n_starts))
    if not 0.0 <= trim < 1.0:
        raise ValueError("trim must be in [0, 1), got {!r}".format(trim))
    sq_features = onp.asarray(sq_features, dtype=float)
    n_points = len(sq_features)
    xyz, other = sq_features[:, :3], sq_features[:, 3:]
    poses = _starting_poses(xyz, gmm, n_starts)
    rng = onp.random.RandomState(seed)

    def posed(pose, index=slice(None)):
        _, rmat, trans = pose
        return onp.hstack([onp.dot(xyz[index], rmat) + trans, other[index]])

    candidates = []
    if len(poses) == 1:
        best = 0
        best_params = onp.zeros(6)
    else:
        subset = slice(None)
        if coarse_points is not None and n_points > coarse_points:
            subset = onp.sort(rng.choice(n_points, coarse_points, replace=False))
        for pose in poses:
            name = pose[0]
            feats = posed(pose, subset)
            params = scipy.optimize.fmin_bfgs(
                prob,
                onp.zeros(6),
                prob_grad,
                args=(feats, gmm, trim),
                maxiter=coarse_maxiter,
                disp=False,
            )
            value = float(prob(params, feats, gmm, trim))
            if not onp.isfinite(value):
                value = onp.inf
            candidates.append(dict(start=name, coarse_score=value, params=params))
            if verbose:
                print("  start {:<22s} coarse score: {:.3f}".format(name, value))
        best = int(onp.argmin([c["coarse_score"] for c in candidates]))
        best_params = candidates[best]["params"]
        if verbose:
            print("Selected start:", poses[best][0])

    fine_subset = slice(None)
    if fine_points is not None and n_points > fine_points:
        fine_subset = onp.sort(rng.choice(n_points, fine_points, replace=False))
    feats = posed(poses[best], fine_subset)
    opt_params = scipy.optimize.fmin_bfgs(
        prob, best_params, prob_grad, args=(feats, gmm, trim), **fmin_kwargs
    )

    # compose starting pose and optimized transformation
    pose_name, rmat0, trans0 = poses[best]
    rmat1 = onp.array(rot3(opt_params[0], opt_params[1], opt_params[2]))
    rmat = onp.dot(rmat0, rmat1)
    trans = onp.dot(trans0, rmat1) + opt_params[3:]
    if pose_name == "identity":
        composed_params = onp.asarray(opt_params, dtype=float)
    else:
        composed_params = onp.concatenate([_euler_from_rot3(rmat), trans])

    final_feats = onp.hstack([onp.dot(xyz, rmat) + trans, other])
    final_score, final_objective = _score_features(final_feats, gmm, trim)
    check_score = final_objective if trim > 0 else final_score
    info = dict(
        n_starts=len(poses),
        trim=float(trim),
        selected_start=pose_name,
        opt_params=[float(p) for p in composed_params],
        residual_params=[float(p) for p in opt_params],
        final_score=final_score,
        final_objective=final_objective,
        suspect=bool(not check_score <= SUSPECT_SCORE),
        suspect_threshold=SUSPECT_SCORE,
        candidates=[
            dict(
                start=c["start"],
                coarse_score=(
                    c["coarse_score"] if onp.isfinite(c["coarse_score"]) else None
                ),
            )
            for c in candidates
        ],
    )
    return rmat, trans, info


def fit_xfm_autograd(infile, n_starts=25, trim=0.0, return_info=False, **fmin_kwargs):
    """Align the head model in `infile` (ply) to the head model template.

    Parameters
    ----------
    infile : str
        Cleaned head model (ply).
    n_starts : int
        Number of starting poses for the optimization (between 1 and 25). With 1,
        only the original orientation of the scan is used (original behavior).
    trim : float in [0, 1)
        Fraction of worst-fitting vertices ignored by the alignment.
    return_info : bool
        If True, return a dictionary with scores and the 4x4 transformation matrix
        instead of the raw optimized parameters.

    Returns
    -------
    xyz : array, shape (n_vertices, 3)
        Aligned vertices (mm).
    polys : array, shape (n_faces, 3)
    opt_params or info : array or dict
    """
    new_features, new_polys = get_ply_features(infile)
    gmm, means, stds = _load_gmm_model()

    sq_new_features = squash_features(new_features, means, stds)

    init_score, _ = _score_features(sq_new_features, gmm)
    print("Init score:", init_score)
    if init_score > SUSPECT_SCORE:  # ~?
        print("The input looks wildly mis-aligned (this can be normal).")

    rmat, trans, info = align_features(
        sq_new_features, gmm, n_starts=n_starts, trim=trim, **fmin_kwargs
    )
    info["init_score"] = init_score
    print("Final score:", info["final_score"])
    if trim > 0:
        print("Final trimmed score:", info["final_objective"])
    if info["suspect"]:
        shown_score = info["final_objective"] if trim > 0 else info["final_score"]
        print(
            "WARNING: the final alignment score ({:.2f}) is higher than {}. The head "
            "model is probably NOT aligned correctly. Check the QC report and the "
            "aligned model before printing the headcase.".format(
                shown_score, SUSPECT_SCORE
            ),
            file=sys.stderr,
        )

    # express the transformation in mm: new = old @ rmat_mm + trans_mm
    m, s = onp.asarray(means[:3], float), onp.asarray(stds[:3], float)
    rmat_mm = rmat / s[:, None] * s[None, :]
    trans_mm = trans * s + m - onp.dot(m, rmat_mm)
    unsq_new_xyz = onp.dot(new_features[:, :3], rmat_mm) + trans_mm

    # 4x4 matrix for column vectors: [x', y', z', 1] = matrix @ [x, y, z, 1]
    matrix = onp.eye(4)
    matrix[:3, :3] = rmat_mm.T
    matrix[:3, 3] = trans_mm
    info["matrix"] = matrix.tolist()

    if return_info:
        return unsq_new_xyz, new_polys, info
    return unsq_new_xyz, new_polys, onp.array(info["opt_params"])
