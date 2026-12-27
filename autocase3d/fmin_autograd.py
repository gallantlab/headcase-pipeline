import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import autograd.numpy as np
import numpy as onp
import scipy.optimize
import scipy.special
from autograd import elementwise_grad
from autograd.numpy import cos, sin
from autograd.scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from . import squash_features
from .util import get_ply_features

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(**_kwargs):
        return nullcontext()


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


# Background/outlier component mixed with the head GMM so vertices that the head model
# cannot explain (shoulders, upper chest, scanning debris) smoothly transition to a
# wide background Gaussian instead of pulling the head out of alignment.
# OUTLIER_LOG_LIK_OFFSET (~99th percentile of head-model negative log-likelihood) sets
# the crossover penalty; OUTLIER_SIGMA (in 50 mm squashed units = 500 mm) provides a
# gentle centering gradient when a scan starts far from the origin.
OUTLIER_LOG_LIK_OFFSET = 9.5
OUTLIER_SIGMA = 10.0


class _PreparedGMM:
    """Precomputed GMM precision blocks for fast analytical value & gradient evaluation."""

    def __init__(self, gmm):
        means = onp.asarray(gmm.means_, dtype=onp.float64)
        chol = onp.asarray(gmm.precisions_cholesky_, dtype=onp.float64)
        weights = onp.asarray(gmm.weights_, dtype=onp.float64)
        n_comp, n_feat = means.shape
        self.n_comp = n_comp
        self.n_feat = n_feat

        log_det = onp.sum(
            onp.log(chol.reshape(n_comp, -1)[:, :: n_feat + 1]), axis=1
        )
        self.log_weights = onp.log(weights)
        self.log_det_const = log_det - 0.5 * n_feat * onp.log(2.0 * onp.pi)
        self.const_header = self.log_weights + self.log_det_const
        self.model_center = onp.dot(weights, means[:, :3])

        self.stacked_chol = onp.ascontiguousarray(
            onp.transpose(chol, (1, 0, 2)).reshape(n_feat, -1)
        )
        self.mu_chol = onp.ascontiguousarray(
            onp.einsum("kf,kfg->kg", means, chol).reshape(1, -1)
        )

        if n_feat == 6:
            prec = onp.einsum("kfg,khg->kfh", chol, chol)
            self.P = onp.ascontiguousarray(prec[:, :3, :3])
            self.Q = onp.ascontiguousarray(prec[:, :3, 3:])
            self.hx = onp.ascontiguousarray(
                onp.einsum("kab,kb->ka", self.P, means[:, :3])
                + onp.einsum("kab,kb->ka", self.Q, means[:, 3:])
            )
            self.B_stacked = onp.ascontiguousarray(
                onp.transpose(chol[:, 3:, :], (1, 0, 2)).reshape(3, -1)
            )
            tri_i, tri_j = onp.triu_indices(6)
            self.tri28_i = tri_i
            self.tri28_j = tri_j
            q28 = -0.5 * prec[:, tri_i, tri_j]
            q28[:, tri_i != tri_j] *= 2.0
            y0_full = (-self.mu_chol).reshape(n_comp, 6)
            w28 = onp.empty((28, n_comp), dtype=onp.float64)
            w28[:21] = q28.T
            w28[21:27] = onp.einsum("kij,kj->ki", prec, means).T
            w28[27] = self.const_header - 0.5 * onp.einsum("kg,kg->k", y0_full, y0_full)
            self.W28 = onp.ascontiguousarray(w28)

    def curvature_const(self, c):
        """Constant log-probability offset at x' = 0 using Cholesky factors, shape (n, K)."""
        n = len(c)
        y0 = (c @ self.B_stacked - self.mu_chol).reshape(
            n, self.n_comp, self.n_feat
        )
        return self.const_header[None, :] - 0.5 * onp.einsum("nkg,nkg->nk", y0, y0)


_GMM_CACHE = {}


def _get_prepared_gmm(gmm):
    means = onp.ascontiguousarray(gmm.means_, dtype=onp.float64)
    chol = onp.ascontiguousarray(gmm.precisions_cholesky_, dtype=onp.float64)
    weights = onp.ascontiguousarray(gmm.weights_, dtype=onp.float64)
    digest = hashlib.blake2b(digest_size=16)
    digest.update(memoryview(means).cast("B"))
    digest.update(memoryview(chol).cast("B"))
    digest.update(memoryview(weights).cast("B"))
    key = (means.shape, chol.shape, weights.shape, digest.digest())
    cached = _GMM_CACHE.get(key)
    if cached is None:
        if len(_GMM_CACHE) > 8:
            _GMM_CACHE.clear()
        cached = _PreparedGMM(gmm)
        _GMM_CACHE[key] = cached
    return cached


def _rot3_and_derivs(ph, th, ps):
    cph, sph = onp.cos(ph), onp.sin(ph)
    cth, sth = onp.cos(th), onp.sin(th)
    cps, sps = onp.cos(ps), onp.sin(ps)

    R = onp.array(
        [
            [cth * cps, -cph * sps + sph * sth * cps, sph * sps + cph * sth * cps],
            [cth * sps, cph * cps + sph * sth * sps, -sph * cps + cph * sth * sps],
            [-sth, sph * cth, cph * cth],
        ],
        dtype=onp.float64,
    )
    dR_dph = onp.array(
        [
            [0.0, R[0, 2], -R[0, 1]],
            [0.0, R[1, 2], -R[1, 1]],
            [0.0, R[2, 2], -R[2, 1]],
        ],
        dtype=onp.float64,
    )
    dR_dth = onp.array(
        [
            [-sth * cps, sph * cth * cps, cph * cth * cps],
            [-sth * sps, sph * cth * sps, cph * cth * sps],
            [-cth, -sph * sth, -cph * sth],
        ],
        dtype=onp.float64,
    )
    dR_dps = onp.array(
        [
            [-R[1, 0], -R[1, 1], -R[1, 2]],
            [R[0, 0], R[0, 1], R[0, 2]],
            [0.0, 0.0, 0.0],
        ],
        dtype=onp.float64,
    )
    return R, dR_dph, dR_dth, dR_dps


def _build_phi22(xyz, other):
    """Build 22-column spatial-curvature monomial basis for O(N*K) evaluation."""
    n = len(xyz)
    phi = onp.empty((n, 22), dtype=onp.float64)
    x0, x1, x2 = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    phi[:, 0] = x0 * x0
    phi[:, 1] = x1 * x1
    phi[:, 2] = x2 * x2
    phi[:, 3] = 2.0 * x0 * x1
    phi[:, 4] = 2.0 * x0 * x2
    phi[:, 5] = 2.0 * x1 * x2
    phi[:, 6:15] = (xyz[:, :, None] * other[:, None, :]).reshape(n, 9)
    phi[:, 15:18] = xyz
    phi[:, 18:21] = other
    phi[:, 21] = 1.0
    x_norm2 = phi[:, 0] + phi[:, 1] + phi[:, 2]
    return phi, x_norm2


def _analytic_value_and_grad(
    params, phi, x_norm2, c_const, pgmm, outlier_rejection=True, need_grad=True
):
    params = onp.asarray(params, dtype=onp.float64)
    R, dR_dph, dR_dth, dR_dps = _rot3_and_derivs(params[0], params[1], params[2])
    t = params[3:6]
    n = len(phi)
    K = pgmm.n_comp

    RP = onp.einsum("ia,kab->kib", R, pgmm.P)
    A = -0.5 * onp.einsum("kib,jb->kij", RP, R)
    B = -onp.einsum("ia,kab->kib", R, pgmm.Q)
    Pt = pgmm.P @ t
    w = pgmm.hx - Pt
    u = w @ R.T
    v = -onp.einsum("kab,a->kb", pgmm.Q, t)
    bias = (pgmm.hx - 0.5 * Pt) @ t

    W = onp.empty((22, K), dtype=onp.float64)
    W[0] = A[:, 0, 0]
    W[1] = A[:, 1, 1]
    W[2] = A[:, 2, 2]
    W[3] = A[:, 0, 1]
    W[4] = A[:, 0, 2]
    W[5] = A[:, 1, 2]
    W[6:15] = B.reshape(K, 9).T
    W[15:18] = u.T
    W[18:21] = v.T
    W[21] = bias

    M = phi @ W
    M += c_const
    m_max = M.max(axis=1, keepdims=True)
    M -= m_max
    onp.exp(M, out=M)
    sum_E = M.sum(axis=1)
    head_ll = m_max[:, 0] + onp.log(sum_E)

    if outlier_rejection:
        delta = t - pgmm.model_center
        r_delta = R @ delta
        dist2 = x_norm2 + 2.0 * (phi[:, 15:18] @ r_delta) + float(onp.dot(delta, delta))
        inv_sig2 = 1.0 / (OUTLIER_SIGMA * OUTLIER_SIGMA)
        bg_ll = -OUTLIER_LOG_LIK_OFFSET - 0.5 * inv_sig2 * dist2
        log_lik = onp.logaddexp(head_ll, bg_ll)
        val = -float(onp.mean(log_lik))
        if not need_grad:
            return val, None
        post_head = scipy.special.expit(head_ll - bg_ll)
        post_bg = 1.0 - post_head
    else:
        val = -float(onp.mean(head_ll))
        if not need_grad:
            return val, None
        post_head = onp.ones(n, dtype=onp.float64)
        post_bg = None

    scale = -post_head / (n * sum_E)
    M *= scale[:, None]
    G = phi.T @ M

    Abar = onp.empty((K, 3, 3), dtype=onp.float64)
    Abar[:, 0, 0] = G[0]
    Abar[:, 1, 1] = G[1]
    Abar[:, 2, 2] = G[2]
    Abar[:, 0, 1] = Abar[:, 1, 0] = 0.5 * G[3]
    Abar[:, 0, 2] = Abar[:, 2, 0] = 0.5 * G[4]
    Abar[:, 1, 2] = Abar[:, 2, 1] = 0.5 * G[5]

    Bbar = G[6:15].T.reshape(K, 3, 3)
    ubar = G[15:18].T
    vbar = G[18:21].T
    dbar = G[21]

    g_R = (
        -onp.einsum("kia,kaj->ij", Abar, RP)
        - onp.einsum("kib,kjb->ij", Bbar, pgmm.Q)
        + onp.einsum("ki,kj->ij", ubar, w)
    )
    rt_ubar = ubar @ R
    g_t = (
        -onp.einsum("kab,kb->a", pgmm.P, rt_ubar)
        - onp.einsum("kab,kb->a", pgmm.Q, vbar)
        + dbar @ (pgmm.hx - Pt)
    )

    if outlier_rejection:
        c_bg = inv_sig2 / n
        s0 = c_bg * float(post_bg.sum())
        sx = c_bg * (post_bg @ phi[:, 15:18])
        g_R += onp.outer(sx, delta)
        g_t += sx @ R + s0 * delta

    grad = onp.array(
        [
            float(onp.sum(g_R * dR_dph)),
            float(onp.sum(g_R * dR_dth)),
            float(onp.sum(g_R * dR_dps)),
            float(g_t[0]),
            float(g_t[1]),
            float(g_t[2]),
        ],
        dtype=onp.float64,
    )
    return val, grad


class _CachedObjective:
    """Memoizes fused analytical `(value, grad)` across BFGS function/gradient queries."""

    def __init__(self, phi, x_norm2, c_const, pgmm, outlier_rejection=True):
        self.phi = phi
        self.x_norm2 = x_norm2
        self.c_const = c_const
        self.pgmm = pgmm
        self.outlier_rejection = outlier_rejection
        self._last_x = None
        self._last_val = None
        self._last_grad = None

    def _eval(self, params):
        p = onp.asarray(params, dtype=onp.float64)
        if self._last_x is None or not onp.array_equal(p, self._last_x):
            self._last_x = p.copy()
            self._last_val, self._last_grad = _analytic_value_and_grad(
                self._last_x,
                self.phi,
                self.x_norm2,
                self.c_const,
                self.pgmm,
                outlier_rejection=self.outlier_rejection,
                need_grad=True,
            )

    def fun(self, params):
        self._eval(params)
        return self._last_val

    def jac(self, params):
        self._eval(params)
        return self._last_grad


def _autograd_prob(params, new_feats, the_gmm, outlier_rejection=True):
    rmat = rot3(params[0], params[1], params[2])
    xfm_xyz = np.dot(new_feats[:, :3], rmat) + params[3:]
    xfm_feats = np.concatenate([xfm_xyz, new_feats[:, 3:]], axis=1)
    log_prob = _estimate_log_gaussian_prob(
        xfm_feats, the_gmm.means_, the_gmm.precisions_cholesky_
    )
    head_ll = logsumexp(log_prob + np.log(the_gmm.weights_)[None, :], axis=1)
    if outlier_rejection:
        model_center = onp.dot(the_gmm.weights_, the_gmm.means_[:, :3])
        dist2 = np.sum(np.square(xfm_xyz - model_center[None, :]), axis=1)
        bg_ll = -OUTLIER_LOG_LIK_OFFSET - 0.5 * dist2 / (OUTLIER_SIGMA**2)
        log_lik = logsumexp(np.stack([head_ll, bg_ll], axis=1), axis=1)
    else:
        log_lik = head_ll
    return -np.mean(log_lik)


_autograd_prob_grad = elementwise_grad(_autograd_prob)


def prob(params, new_feats, the_gmm, outlier_rejection=True):
    """Negative mean log-likelihood of the transformed features under the head mixture.

    Parameters
    ----------
    params : array, shape (6,)
        Three rotation angles followed by three translations.
    new_feats : array, shape (n_points, 6)
        Squashed features (xyz + smoothed curvatures).
    the_gmm : sklearn.mixture.GaussianMixture
    outlier_rejection : bool, optional
        If True (default), mix the head GMM with a wide background Gaussian so
        points far outside the head model (e.g., shoulders or scanning debris) are
        automatically downweighted without a manual trim percentage.
    """
    if not isinstance(params, onp.ndarray) or gmm_n_features(the_gmm) != 6:
        return _autograd_prob(params, new_feats, the_gmm, outlier_rejection)
    feats = onp.asarray(new_feats, dtype=onp.float64)
    pgmm = _get_prepared_gmm(the_gmm)
    phi, x_norm2 = _build_phi22(feats[:, :3], feats[:, 3:])
    c_const = pgmm.curvature_const(feats[:, 3:])
    val, _ = _analytic_value_and_grad(
        params,
        phi,
        x_norm2,
        c_const,
        pgmm,
        outlier_rejection=outlier_rejection,
        need_grad=False,
    )
    return val


def prob_grad(params, new_feats, the_gmm, outlier_rejection=True):
    """Analytical gradient of `prob` with respect to `params`."""
    if gmm_n_features(the_gmm) != 6:
        return _autograd_prob_grad(params, new_feats, the_gmm, outlier_rejection)
    feats = onp.asarray(new_feats, dtype=onp.float64)
    pgmm = _get_prepared_gmm(the_gmm)
    phi, x_norm2 = _build_phi22(feats[:, :3], feats[:, 3:])
    c_const = pgmm.curvature_const(feats[:, 3:])
    _, grad = _analytic_value_and_grad(
        params,
        phi,
        x_norm2,
        c_const,
        pgmm,
        outlier_rejection=outlier_rejection,
        need_grad=True,
    )
    return grad


def gmm_n_features(the_gmm):
    return int(the_gmm.means_.shape[1])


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


# Alignments whose posterior-weighted head score exceeds SUSPECT_SCORE or whose
# estimated head-inlier fraction falls below MIN_INLIER_FRACTION are flagged.
SUSPECT_SCORE = 6.0
MIN_INLIER_FRACTION = 0.25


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
    feats = onp.asarray(feats, dtype=onp.float64)
    if len(feats) == 0:
        return onp.empty(0, dtype=onp.float64)
    pgmm = _get_prepared_gmm(gmm)
    n_comp, n_feat = pgmm.n_comp, pgmm.n_feat
    parts = []
    with threadpool_limits(limits=1, user_api="blas"):
        if n_feat == 6:
            tri_i, tri_j, w28 = pgmm.tri28_i, pgmm.tri28_j, pgmm.W28
            for start in range(0, len(feats), batch_size):
                chunk = feats[start : start + batch_size]
                phi28 = onp.empty((len(chunk), 28), dtype=onp.float64)
                phi28[:, :21] = chunk[:, tri_i] * chunk[:, tri_j]
                phi28[:, 21:27] = chunk
                phi28[:, 27] = 1.0
                log_prob_w = phi28 @ w28
                m_max = log_prob_w.max(axis=1, keepdims=True)
                log_prob_w -= m_max
                onp.exp(log_prob_w, out=log_prob_w)
                parts.append(m_max[:, 0] + onp.log(log_prob_w.sum(axis=1)))
        else:
            for start in range(0, len(feats), batch_size):
                chunk = feats[start : start + batch_size]
                y = (chunk @ pgmm.stacked_chol - pgmm.mu_chol).reshape(
                    -1, n_comp, n_feat
                )
                log_prob_w = pgmm.const_header[None, :] - 0.5 * onp.einsum(
                    "nkg,nkg->nk", y, y
                )
                m_max = log_prob_w.max(axis=1, keepdims=True)
                log_prob_w -= m_max
                onp.exp(log_prob_w, out=log_prob_w)
                parts.append(m_max[:, 0] + onp.log(log_prob_w.sum(axis=1)))
    return onp.concatenate(parts)


def _score_features(feats, gmm):
    """Evaluate inlier, untrimmed, and mixture alignment scores in bounded memory."""
    feats = onp.asarray(feats, dtype=float)
    head_ll = _point_log_likelihood(feats, gmm)
    untrimmed_score = float(-onp.mean(head_ll))
    model_center = onp.dot(gmm.weights_, gmm.means_[:, :3])
    dist2 = onp.sum((feats[:, :3] - model_center[None, :]) ** 2, axis=1)
    bg_ll = -OUTLIER_LOG_LIK_OFFSET - 0.5 * dist2 / (OUTLIER_SIGMA**2)
    post_head = scipy.special.expit(head_ll - bg_ll)
    inlier_fraction = float(onp.mean(post_head))
    inlier_weight = float(onp.sum(post_head))
    if inlier_weight > 1e-12:
        inlier_score = float(onp.sum(post_head * (-head_ll)) / inlier_weight)
    else:
        inlier_score = untrimmed_score
    final_objective = float(-onp.mean(onp.logaddexp(head_ll, bg_ll)))
    return dict(
        final_score=inlier_score,
        untrimmed_score=untrimmed_score,
        inlier_fraction=inlier_fraction,
        final_objective=final_objective,
    )


def align_features(
    sq_features,
    gmm,
    n_starts=25,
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
    randomly sampled vertices, and final scores are evaluated over all points in
    batches.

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
    sq_features = onp.asarray(sq_features, dtype=onp.float64)
    n_points = len(sq_features)
    xyz, other = sq_features[:, :3], sq_features[:, 3:]
    poses = _starting_poses(xyz, gmm, n_starts)
    rng = onp.random.RandomState(seed)
    pgmm = _get_prepared_gmm(gmm)

    candidates = []
    subset = None
    c_const_sub = None
    with threadpool_limits(limits=1, user_api="blas"):
        if len(poses) == 1:
            best = 0
            best_params = onp.zeros(6)
        else:
            subset = slice(None)
            if coarse_points is not None and n_points > coarse_points:
                subset = onp.sort(rng.choice(n_points, coarse_points, replace=False))
            xyz_sub = xyz[subset]
            other_sub = other[subset]
            c_const_sub = pgmm.curvature_const(other_sub)

            def _run_coarse_pose(pose):
                with threadpool_limits(limits=1, user_api="blas"):
                    name, rmat0, trans0 = pose
                    posed_xyz = onp.dot(xyz_sub, rmat0) + trans0
                    phi_sub, x_norm2_sub = _build_phi22(posed_xyz, other_sub)
                    obj = _CachedObjective(phi_sub, x_norm2_sub, c_const_sub, pgmm)
                    params = scipy.optimize.fmin_bfgs(
                        obj.fun,
                        onp.zeros(6),
                        obj.jac,
                        maxiter=coarse_maxiter,
                        disp=False,
                    )
                    value = float(obj.fun(params))
                    if not onp.isfinite(value):
                        value = onp.inf
                    return dict(start=name, coarse_score=value, params=params)

            n_workers = min(len(poses), os.cpu_count() or 1, 8)
            if n_workers > 1:
                with ThreadPoolExecutor(max_workers=n_workers) as executor:
                    candidates = list(executor.map(_run_coarse_pose, poses))
            else:
                candidates = [_run_coarse_pose(pose) for pose in poses]
            if verbose:
                for cand in candidates:
                    print(
                        "  start {:<22s} coarse score: {:.3f}".format(
                            cand["start"], cand["coarse_score"]
                        )
                    )
            best = int(onp.argmin([c["coarse_score"] for c in candidates]))
            best_params = candidates[best]["params"]
            if verbose:
                print("Selected start:", poses[best][0])

        fine_subset = slice(None)
        if fine_points is not None and n_points > fine_points:
            fine_subset = onp.sort(rng.choice(n_points, fine_points, replace=False))

        _, rmat_b, trans_b = poses[best]
        posed_fine_xyz = onp.dot(xyz[fine_subset], rmat_b) + trans_b
        other_fine = other[fine_subset]
        phi_fine, x_norm2_fine = _build_phi22(posed_fine_xyz, other_fine)
        if (
            c_const_sub is not None
            and isinstance(subset, slice)
            and isinstance(fine_subset, slice)
        ):
            c_const_fine = c_const_sub
        else:
            c_const_fine = pgmm.curvature_const(other_fine)
        fine_obj = _CachedObjective(phi_fine, x_norm2_fine, c_const_fine, pgmm)
        opt_params = scipy.optimize.fmin_bfgs(
            fine_obj.fun, best_params, fine_obj.jac, **fmin_kwargs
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
    scores = _score_features(final_feats, gmm)
    suspect = bool(
        not (
            scores["final_score"] <= SUSPECT_SCORE
            and scores["inlier_fraction"] >= MIN_INLIER_FRACTION
        )
    )
    info = dict(
        n_starts=len(poses),
        selected_start=pose_name,
        opt_params=[float(p) for p in composed_params],
        residual_params=[float(p) for p in opt_params],
        final_score=scores["final_score"],
        untrimmed_score=scores["untrimmed_score"],
        inlier_fraction=scores["inlier_fraction"],
        min_inlier_fraction=MIN_INLIER_FRACTION,
        final_objective=scores["final_objective"],
        suspect=suspect,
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


def fit_xfm_autograd(infile, n_starts=25, return_info=False, **fmin_kwargs):
    """Align the head model in `infile` (ply) to the head model template.

    Parameters
    ----------
    infile : str
        Cleaned head model (ply).
    n_starts : int
        Number of starting poses for the optimization (between 1 and 25). With 1,
        only the original orientation of the scan is used (original behavior).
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

    init_score = float(-onp.mean(_point_log_likelihood(sq_new_features, gmm)))
    print("Init score:", init_score)
    if init_score > SUSPECT_SCORE:  # ~?
        print("The input looks wildly mis-aligned (this can be normal).")

    rmat, trans, info = align_features(
        sq_new_features, gmm, n_starts=n_starts, **fmin_kwargs
    )
    info["init_score"] = init_score
    print(
        "Final score: {:.3f} ({:.0f}% head inliers; all vertices: {:.3f})".format(
            info["final_score"],
            100 * info["inlier_fraction"],
            info["untrimmed_score"],
        )
    )
    if info["suspect"]:
        if not (info["final_score"] <= SUSPECT_SCORE):
            print(
                "WARNING: the final alignment score ({:.2f}) is higher than {}. The "
                "head model is probably NOT aligned correctly. Check the QC report "
                "and the aligned model before printing the headcase.".format(
                    info["final_score"], SUSPECT_SCORE
                ),
                file=sys.stderr,
            )
        if not (info["inlier_fraction"] >= MIN_INLIER_FRACTION):
            print(
                "WARNING: only {:.0f}% of the scan fits the head model (expected at "
                "least {:.0f}%). Check the QC report, alignment, and scale before "
                "printing the headcase.".format(
                    100 * info["inlier_fraction"], 100 * MIN_INLIER_FRACTION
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
