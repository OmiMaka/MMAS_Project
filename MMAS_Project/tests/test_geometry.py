"""Properties of the score that the report states and derives (Sec. 3-4, Appendix A). CPU, < 5 s."""
import os
import sys

import numpy as np
import pytest
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mmas.data import Bundle, load_bundle                                         # noqa: E402
from mmas.geometry import (ALPHA, GAMMA, em_prior, propagate, sinkhorn, softmax,   # noqa: E402
                           unit, wo_fit_soft, wo_scores, whiten_op, METHODS)
from mmas.pipeline import predict_part, sha256_array                              # noqa: E402


def blobs(C=6, D=12, n=40, seed=0, sizes=None):
    rng = np.random.default_rng(seed)
    mu = unit(rng.normal(size=(C, D)))
    sizes = sizes or [n] * C
    y = np.concatenate([np.full(s, c) for c, s in enumerate(sizes)])
    Z = unit(mu[y] + 0.3 * rng.normal(size=(len(y), D)))
    return Z, y, mu


def test_sinkhorn_marginals():
    """Rows sum to one exactly; the fixed 100 iterations bring every column within 2% of N/C (exact in the limit)."""
    Z, y, mu = blobs()
    for it, tol in ((100, 0.02), (2000, 1e-6)):
        Q = sinkhorn(Z @ mu.T, it=it)
        assert np.allclose(Q.sum(1), 1, atol=1e-9)
        assert np.abs(Q.sum(0) / (len(Z) / len(mu)) - 1).max() < tol


def test_cosine_is_the_identity_metric_special_case():
    """Eq. (3) with Sigma = I and mu_c = t_c ranks classes exactly as cosine."""
    Z, y, T = blobs()
    assert np.array_equal(wo_scores(Z, T, np.eye(T.shape[1])).argmax(1), (Z @ T.T).argmax(1))


def test_shrinkage_bounds_when_singular():
    """N < D: Sigma_W is singular, yet Sigma_hat is invertible, weights <= 1/(gamma*lbar), kappa <= 1 + 9 lmax/lbar."""
    rng = np.random.default_rng(1)
    Z = unit(rng.normal(size=(20, 64)))
    Q = np.eye(4)[rng.integers(0, 4, 20)]
    M, Wi = wo_fit_soft(Z, Q, GAMMA)
    w = (Q.T @ Z) / Q.sum(0)[:, None]
    Sw = (Z.T @ Z - (w.T * Q.sum(0)) @ w) / len(Z)
    lam = np.linalg.eigvalsh(Sw)
    lbar = np.trace(Sw) / 64
    assert np.sum(lam > 1e-12) <= 20 - 4                       # rank <= N - C
    S_hat = np.linalg.inv(Wi)
    lh = np.linalg.eigvalsh(S_hat)
    assert lh.min() >= GAMMA * lbar * (1 - 1e-9)
    assert np.linalg.eigvalsh(Wi).max() <= 1 / (GAMMA * lbar) * (1 + 1e-9)
    assert lh.max() / lh.min() <= 1 + 9 * lam.max() / lbar + 1e-6


def test_em_prior_recovers_skewed_proportions():
    Z, y, mu = blobs(sizes=[200, 100, 50, 25, 12, 6], seed=3)
    pi, Q = em_prior((Z @ mu.T) / 0.05)
    true = np.bincount(y) / len(y)
    assert np.abs(pi - true).max() < 0.03
    assert np.allclose(Q.sum(1), 1)


@pytest.mark.parametrize("rho", [10, 50])
def test_proposition1_bound_holds_for_sinkhorn(rho):
    """Balanced pseudo-labels put at most sum_c min(n_c/N, 1/C) of their mass on the true classes (exact marginals),
    and at most sum_c min(n_c, column_c)/N for the column sums the solver actually reaches."""
    C = 8
    sizes = [max(1, int(round(100 * rho ** (-c / (C - 1))))) for c in range(C)]
    Z, y, mu = blobs(C=C, sizes=sizes, seed=4)
    p = np.bincount(y) / len(y)
    for it in (100, 2000):
        Q = sinkhorn((Z @ mu.T) * 5, it=it)                    # informative scores: the bound is what limits
        mass = Q[np.arange(len(y)), y].mean()
        assert mass <= np.minimum(np.bincount(y), Q.sum(0)).sum() / len(y) + 1e-9
    assert mass <= np.minimum(p, 1 / C).sum() + 1e-6          # 2000 iterations: marginals exact to 1e-6


def test_label_propagation_contracts():
    """||P_t - P*|| <= alpha^t ||P0 - P*|| with a row-normalized graph (Appendix A.5)."""
    Z, y, mu = blobs(seed=5)
    Q0 = softmax(Z @ mu.T * 5)
    Wi = np.eye(Z.shape[1])
    P10 = propagate(Z, Q0, Wi, iters=10)
    P200 = propagate(Z, Q0, Wi, iters=200)
    P0 = propagate(Z, Q0, Wi, iters=0)
    assert np.abs(P10 - P200).max() <= ALPHA ** 10 * np.abs(P0 - P200).max() + 1e-12


def test_toy_example_numbers():
    """Sec. 4 toy example: whitened sample (0, -1), d^2 = 0.72 / 2.32, errors 39.1% (cosine) and 23.5% (LDA)."""
    S = np.array([[13., 12.], [12., 13.]])
    Wm = whiten_op(np.linalg.inv(S))
    assert np.allclose(Wm @ np.array([-2., -3.]), [0, -1])
    dog, cat = Wm @ np.array([1., 0.]), Wm @ np.array([-1., 0.])
    assert np.allclose(dog, [0.6, -0.4]) and np.allclose(cat, [-0.6, 0.4])
    assert np.isclose(np.sum((np.array([0, -1]) - dog) ** 2), 0.72)
    assert np.isclose(np.sum((np.array([0, -1]) - cat) ** 2), 2.32)
    d2 = np.array([2., 0.]) @ np.linalg.solve(S, np.array([2., 0.]))
    assert np.isclose(d2, 2.08)
    assert round(100 * norm.cdf(-1 / np.sqrt(13)), 1) == 39.1
    assert round(100 * norm.cdf(-np.sqrt(d2) / 2), 1) == 23.5


def test_methods_never_read_labels(tmp_path):
    """Shuffling the labels of a bundle leaves every balanced prediction unchanged (labels are only for scoring)."""
    import subprocess
    subprocess.run([sys.executable, "scripts/make_synthetic.py", "--out", str(tmp_path)], cwd=ROOT, check=True,
                   capture_output=True)
    b = load_bundle(str(tmp_path / "synthetic_imagebind.npz"), "synthetic/imagebind")
    b2 = Bundle(b.name, b.Z, np.random.default_rng(0).permutation(b.y), b.names, b.T)
    for m in METHODS:
        p1, _, _ = predict_part(b, "evaluate", f"{m} | T", "balanced|None")
        p2, _, _ = predict_part(b2, "evaluate", f"{m} | T", "balanced|None")
        assert sha256_array(p1) == sha256_array(p2), m
