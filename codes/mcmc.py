"""
Unified Metropolis–Hastings MCMC for MAPSI weight covariance and orientation moments.

Uses low-rank / sparse quadratic forms — never builds dense H.
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from numba import jit
from scipy import sparse

from .calculations import ones_kernel
from .data import MapsiData
from .integration import (
    integrate_kernel_sphere,
    integrate_spherical_square_gradient,
    precompute_triangle_quadrature,
)
from .mesh import kurihara_mesh
from .options import MapsiOptions


@jit(nopython=True, fastmath=True, cache=True)
def _sample_w_numba(w: np.ndarray, kappa: float, gauss: np.ndarray, u: float) -> np.ndarray:
    """Stereographic / √w proposal; gauss ~ N(0,I), u ~ U(0,1)."""
    dims = w.shape[0]
    v = np.empty(dims, dtype=np.float64)
    for i in range(dims):
        v[i] = np.sqrt(max(w[i], 0.0))
    neww = gauss.copy()
    dot = 0.0
    for i in range(dims):
        dot += v[i] * neww[i]
    for i in range(dims):
        neww[i] -= v[i] * dot
    nrm = 0.0
    for i in range(dims):
        nrm += neww[i] * neww[i]
    nrm = np.sqrt(nrm)
    if nrm < 1e-30:
        return w.copy()
    scale = kappa * (u ** (1.0 / (dims - 1))) / nrm
    for i in range(dims):
        neww[i] = v[i] + neww[i] * scale
        neww[i] = neww[i] * neww[i]
    s = 0.0
    for i in range(dims):
        s += neww[i]
    if s <= 0:
        return w.copy()
    for i in range(dims):
        neww[i] /= s
    return neww


def sample_w(w: np.ndarray, kappa: float, rng: np.random.Generator) -> np.ndarray:
    """Stereographic / √w simplex proposal."""
    dims = len(w)
    gauss = rng.standard_normal(dims)
    u = float(rng.random())
    return _sample_w_numba(np.asarray(w, dtype=np.float64), kappa, gauss, u)


class _FastPosterior:
    """
    Evaluate transformed quadratic form without dense H.

    H = D (A_s^T A_s + λ M B) D,  f = f_raw * inv(Aeq)
    with D = diag(1/Aeq), sampling variable cur = Aeq ⊙ w.
    """

    def __init__(self, A: np.ndarray, Aeq: np.ndarray, B, data: MapsiData, minlambda: float):
        self.M = len(data.I)
        scale = (data.c / data.sigma) ** 2
        self.As = A * scale[:, None]  # (M, Nv)
        self.Aeq = np.asarray(Aeq, dtype=np.float64).ravel()
        self.inv = 1.0 / self.Aeq
        self.B = B.tocsr() if sparse.issparse(B) else np.asarray(B, dtype=np.float64)
        self.lamM = float(minlambda) * self.M
        self.f_raw = np.sum(
            ((data.b - data.I) * data.c / data.sigma**2)[:, None] * A, axis=0
        )

    def quadratic(self, cur: np.ndarray) -> float:
        v = cur * self.inv
        Av = self.As @ v
        if sparse.issparse(self.B):
            Bv = self.B @ v
            vBv = float(v @ Bv)
        else:
            vBv = float(v @ self.B @ v)
        return float(Av @ Av) + self.lamM * vBv

    def linear(self, cur: np.ndarray) -> float:
        v = cur * self.inv
        return float(self.f_raw @ v)

    def loglik(self, cur: np.ndarray) -> float:
        return -0.5 * self.quadratic(cur) - self.linear(cur)


def _mc_chain_fast(
    As: np.ndarray,
    inv: np.ndarray,
    B_data,
    B_indices,
    B_indptr,
    B_shape,
    B_is_sparse: bool,
    B_dense: np.ndarray | None,
    f_raw: np.ndarray,
    lamM: float,
    Aeq: np.ndarray,
    w0: np.ndarray,
    trials: int,
    kappa: float,
    MOM: np.ndarray | None,
    seed: int,
) -> tuple[np.ndarray, float]:
    """MH chain with fast quadratic forms (joblib-picklable args)."""
    rng = np.random.default_rng(seed)
    Aeq = np.asarray(Aeq, dtype=np.float64).ravel()
    cur = Aeq * w0
    dims = len(w0)

    if B_is_sparse:
        B = sparse.csr_matrix((B_data, B_indices, B_indptr), shape=B_shape)
    else:
        B = B_dense

    def ll(c: np.ndarray) -> float:
        v = c * inv
        Av = As @ v
        if B_is_sparse:
            vBv = float(v @ (B @ v))
        else:
            vBv = float(v @ B @ v)
        return -0.5 * (float(Av @ Av) + lamM * vBv) - float(f_raw @ v)

    if MOM is None:
        samples = np.zeros((dims, trials), dtype=np.float64)
    else:
        samples = np.zeros((MOM.shape[0], trials), dtype=np.float64)

    llcur = ll(cur)
    accepted = 0
    for i in range(trials):
        nxt = sample_w(cur, kappa, rng)
        llnext = ll(nxt)
        if (llnext - llcur) > np.log(rng.random()):
            cur = nxt
            llcur = llnext
            accepted += 1
        if MOM is None:
            samples[:, i] = cur / Aeq
        else:
            samples[:, i] = MOM @ cur
    return samples, accepted / trials


def _pack_B(B):
    if sparse.issparse(B):
        B = B.tocsr()
        return B.data, B.indices, B.indptr, B.shape, True, None
    Bd = np.asarray(B, dtype=np.float64)
    return np.array([]), np.array([]), np.array([]), Bd.shape, False, Bd


def _tune_kappa_fast(post: _FastPosterior, Aeq, w, MOM, target=(0.35, 0.40), max_iter=500) -> float:
    B_data, B_indices, B_indptr, B_shape, B_is_sparse, B_dense = _pack_B(post.B)
    kappas = np.array([1.0 / len(w), 0.0])
    for _ in range(max_iter):
        _, acc = _mc_chain_fast(
            post.As,
            post.inv,
            B_data,
            B_indices,
            B_indptr,
            B_shape,
            B_is_sparse,
            B_dense,
            post.f_raw,
            post.lamM,
            Aeq,
            w,
            1000,
            kappas[0],
            MOM,
            seed=0,
        )
        if acc < target[0]:
            kappas[0] = 0.5 * (kappas[0] + kappas[1])
        elif acc > target[1]:
            kappas[1] = kappas[0]
            kappas[0] *= 2.0
        else:
            return float(kappas[0])
    raise RuntimeError("Could not achieve desired MCMC acceptance rate")


def mapsi_mcmc(
    A: np.ndarray,
    w: np.ndarray,
    minlambda: float,
    data: MapsiData,
    opts: MapsiOptions,
    verts: np.ndarray | None = None,
    simp: np.ndarray | None = None,
    Aeq: np.ndarray | None = None,
    B=None,
) -> np.ndarray:
    """Estimate weight covariance via MH. Returns (Nv, Nv) covariance."""
    w = np.asarray(w, dtype=np.float64).ravel()
    if verts is None or simp is None:
        verts, simp = kurihara_mesh(opts.N)
    if Aeq is None or B is None:
        quad = precompute_triangle_quadrature(verts, simp, opts.n_sub)
        if Aeq is None:
            Aeq = integrate_kernel_sphere(
                ones_kernel, simp, verts, 0.0, opts.n_sub, n_jobs=1, quad_records=quad, constant_kernel=True
            ).ravel()
        if B is None:
            B = integrate_spherical_square_gradient(verts, simp, n_jobs=opts.n_jobs, sparse_out=True)

    post = _FastPosterior(A, Aeq, B, data, minlambda)
    print("Tuning MCMC kappa...")
    kappa = _tune_kappa_fast(post, Aeq, w, MOM=None)
    print(f"kappa = {kappa:.6g}")

    import os

    n_jobs = os.cpu_count() or 1 if opts.n_jobs == -1 else max(1, abs(opts.n_jobs) if opts.n_jobs != 0 else 1)
    n_jobs = max(1, min(n_jobs, opts.mctrials))
    trials_per = int(np.ceil(opts.mctrials / n_jobs))
    print(f"MCMC: {n_jobs} chains × {trials_per} trials (fast quad forms)...")

    B_data, B_indices, B_indptr, B_shape, B_is_sparse, B_dense = _pack_B(post.B)
    results = Parallel(n_jobs=n_jobs)(
        delayed(_mc_chain_fast)(
            post.As,
            post.inv,
            B_data,
            B_indices,
            B_indptr,
            B_shape,
            B_is_sparse,
            B_dense,
            post.f_raw,
            post.lamM,
            Aeq,
            w,
            trials_per,
            kappa,
            None,
            seed=1000 + i,
        )
        for i in range(n_jobs)
    )
    samples = np.hstack([r[0] for r in results])
    acc = float(np.mean([r[1] for r in results]))
    print(f"MC acceptance: {acc:.3f}")
    return np.cov(samples)


def _moments_out_nodes() -> np.ndarray:
    out_nodes = []
    for i in range(1, 4):
        for j in range(1, 4):
            for k in range(1, 4):
                for l in range(1, 4):
                    if l < k or k < j or j < i:
                        continue
                    out_nodes.append([i, j, k, l])
    return np.asarray(out_nodes, dtype=np.float64)


def moments_kernel(in_angles: np.ndarray, out_nodes: np.ndarray) -> np.ndarray:
    in_angles = np.atleast_2d(np.asarray(in_angles, dtype=np.float64))
    out_nodes = np.asarray(out_nodes, dtype=np.float64)
    if out_nodes.ndim == 1:
        out_nodes = out_nodes.reshape(1, -1)
    phi = in_angles[:, 0:1]
    theta = in_angles[:, 1:2]
    ux = np.sin(theta) * np.cos(phi)
    uy = np.sin(theta) * np.sin(phi)
    uz = np.cos(theta)
    K = in_angles.shape[0]
    M = out_nodes.shape[0]
    val = np.ones((K, M), dtype=np.float64)
    comps = {1: ux, 2: uy, 3: uz}
    for ind in range(4):
        col = np.zeros((K, M), dtype=np.float64)
        for axis, arr in comps.items():
            mask = out_nodes[:, ind] == axis
            if np.any(mask):
                col[:, mask] = arr
        val *= col
    if K == 1:
        return val[0, :]
    return val


def mapsi_moments_mcmc(
    A: np.ndarray,
    w: np.ndarray,
    minlambda: float,
    data: MapsiData,
    opts: MapsiOptions,
    verts: np.ndarray | None = None,
    simp: np.ndarray | None = None,
    Aeq: np.ndarray | None = None,
    B=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample orientation tensor moments (15 fourth-order independent components)."""
    w = np.asarray(w, dtype=np.float64).ravel()
    if verts is None or simp is None:
        verts, simp = kurihara_mesh(opts.N)
    quad = precompute_triangle_quadrature(verts, simp, opts.n_sub)
    if Aeq is None:
        Aeq = integrate_kernel_sphere(
            ones_kernel, simp, verts, 0.0, opts.n_sub, n_jobs=1, quad_records=quad, constant_kernel=True
        ).ravel()
    if B is None:
        B = integrate_spherical_square_gradient(verts, simp, n_jobs=opts.n_jobs, sparse_out=True)

    out_nodes = _moments_out_nodes()
    print("Assembling moments matrix MOM...")
    MOM = integrate_kernel_sphere(
        moments_kernel,
        simp,
        verts,
        out_nodes,
        opts.n_sub,
        n_jobs=opts.n_jobs,
        quad_records=quad,
    )
    MOM = MOM / Aeq[None, :]

    post = _FastPosterior(A, Aeq, B, data, minlambda)
    print("Tuning MCMC kappa (moments)...")
    kappa = _tune_kappa_fast(post, Aeq, w, MOM=MOM)
    print(f"kappa = {kappa:.6g}")

    import os

    n_jobs = os.cpu_count() or 1 if opts.n_jobs == -1 else max(1, opts.n_jobs)
    n_jobs = max(1, min(n_jobs, opts.mctrials))
    trials_per = int(np.ceil(opts.mctrials / n_jobs))
    print(f"Moments MCMC: {n_jobs} chains × {trials_per} trials (fast quad forms)...")

    B_data, B_indices, B_indptr, B_shape, B_is_sparse, B_dense = _pack_B(post.B)
    results = Parallel(n_jobs=n_jobs)(
        delayed(_mc_chain_fast)(
            post.As,
            post.inv,
            B_data,
            B_indices,
            B_indptr,
            B_shape,
            B_is_sparse,
            B_dense,
            post.f_raw,
            post.lamM,
            Aeq,
            w,
            trials_per,
            kappa,
            MOM,
            seed=2000 + i,
        )
        for i in range(n_jobs)
    )
    samples = np.hstack([r[0] for r in results])
    acc = float(np.mean([r[1] for r in results]))
    print(f"MC acceptance: {acc:.3f}")
    at_mode = MOM @ (Aeq * w)
    return samples, at_mode
