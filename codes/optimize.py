"""
MAPSI MAP estimation: quadratic program + Monte Carlo cross-validation.

Uses OSQP (convex QP) when available, with SLSQP fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from joblib import Parallel, delayed
from scipy import sparse
from scipy.optimize import minimize

from .calculations import ones_kernel
from .data import MapsiData
from .integration import (
    integrate_kernel_sphere,
    integrate_spherical_square_gradient,
    precompute_triangle_quadrature,
)
from .mesh import kurihara_mesh
from .options import MapsiOptions

try:
    import osqp

    HAS_OSQP = True
except ImportError:  # pragma: no cover
    HAS_OSQP = False


@dataclass
class MapsiResult:
    w: np.ndarray
    wse: np.ndarray
    verts: np.ndarray
    simp: np.ndarray
    lambdas: np.ndarray
    scores: np.ndarray
    minlambda: float
    minlambdase: float
    A: np.ndarray
    Aeq: np.ndarray
    B: np.ndarray  # may be sparse CSR/CSC
    wcovse: Optional[np.ndarray] = None


def _as_dense_or_sparse_add(left: np.ndarray, right, coeff: float = 1.0):
    """Return left + coeff * right, preserving sparsity of right when useful."""
    if sparse.issparse(right):
        # OSQP wants sparse P; keep H sparse if possible
        return sparse.csc_matrix(left) + coeff * right.tocsc()
    return left + coeff * right


def descent(
    w0: np.ndarray,
    A: np.ndarray,
    I: np.ndarray,
    sigma: np.ndarray,
    c: np.ndarray,
    b: np.ndarray,
    Aeq: np.ndarray,
    beq: float,
    B,
    lambda_: float,
    opttol: float = 1e-8,
    steptol: float = 1e-12,
) -> tuple[np.ndarray, int]:
    """
    Solve the MAP quadratic program:

        min  1/2 w' H w + f' w
        s.t. Aeq w = beq,  w >= 0

    where H = (A .* (c/sigma)^2)' A / M + lambda B
          f = mean(((b-I)*c/sigma^2) .* A, axis=0)
    """
    M = len(I)
    scale = (c / sigma) ** 2
    As = A * scale[:, None]
    H_data = (As.T @ A) / M
    H = _as_dense_or_sparse_add(H_data, B, lambda_)
    if sparse.issparse(H):
        H = 0.5 * (H + H.T)
    else:
        H = 0.5 * (H + H.T)

    coef = (b - I) * c / sigma**2
    f = np.mean(coef[:, None] * A, axis=0)

    Aeq = np.asarray(Aeq, dtype=np.float64).ravel()
    n = len(w0)

    if HAS_OSQP:
        return _descent_osqp(w0, H, f, Aeq, beq, opttol, steptol)
    return _descent_slsqp(w0, H, f, Aeq, beq, opttol)


def _descent_osqp(
    w0: np.ndarray,
    H,
    f: np.ndarray,
    Aeq: np.ndarray,
    beq: float,
    opttol: float,
    steptol: float,
) -> tuple[np.ndarray, int]:
    n = len(w0)
    P = sparse.csc_matrix(H) if not sparse.issparse(H) else H.tocsc()
    # Constraints: Aeq w = beq,  w >= 0
    A_con = sparse.vstack(
        [sparse.csc_matrix(Aeq.reshape(1, -1)), sparse.eye(n, format="csc")],
        format="csc",
    )
    l = np.concatenate([[beq], np.zeros(n)])
    u = np.concatenate([[beq], np.full(n, np.inf)])

    prob = osqp.OSQP()
    prob.setup(
        P=P,
        q=np.asarray(f, dtype=np.float64),
        A=A_con,
        l=l,
        u=u,
        verbose=False,
        eps_abs=max(opttol, steptol),
        eps_rel=max(opttol, steptol),
        max_iter=20000,
        polishing=True,
        warm_starting=True,
    )
    prob.warm_start(x=np.asarray(w0, dtype=np.float64))
    res = prob.solve()
    status = getattr(res.info, "status_val", None)
    # OSQP: 1 solved, 2 solved inaccurate
    ok = status in (1, 2) or str(getattr(res.info, "status", "")).lower().startswith("solved")
    if res.x is None:
        return _descent_slsqp(w0, H, f, Aeq, beq, opttol)
    w = np.maximum(np.asarray(res.x, dtype=np.float64), 0.0)
    s = float(Aeq @ w)
    if s > 0 and abs(s - beq) > 1e-8:
        w = w * (beq / s)
    return w, (1 if ok else 0)


def _descent_slsqp(
    w0: np.ndarray,
    H,
    f: np.ndarray,
    Aeq: np.ndarray,
    beq: float,
    opttol: float,
) -> tuple[np.ndarray, int]:
    if sparse.issparse(H):
        H = H.toarray()
    f = np.asarray(f, dtype=np.float64)

    def objective(w: np.ndarray) -> float:
        return 0.5 * float(w @ H @ w) + float(f @ w)

    def grad(w: np.ndarray) -> np.ndarray:
        return H @ w + f

    cons = {"type": "eq", "fun": lambda w: Aeq @ w - beq, "jac": lambda w: Aeq}
    bounds = [(0.0, None)] * len(w0)
    res = minimize(
        objective,
        w0,
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": opttol, "maxiter": 10000, "disp": False},
    )
    w = np.maximum(res.x, 0.0)
    s = float(Aeq @ w)
    if s > 0 and abs(s - beq) > 1e-8:
        w = w * (beq / s)
    return w, (1 if res.success else 0)


def _crossval_inds(M: int, k: int, rng: np.random.Generator) -> list[np.ndarray]:
    return [rng.permutation(M) for _ in range(k)]


def _cv_fold(
    fold_i: int,
    lambdas: np.ndarray,
    w0: np.ndarray,
    traininds: list[np.ndarray],
    testinds: list[np.ndarray],
    A: np.ndarray,
    I: np.ndarray,
    sigma: np.ndarray,
    c: np.ndarray,
    b: np.ndarray,
    Aeq: np.ndarray,
    beq: float,
    B,
    opttol: float,
    steptol: float,
) -> np.ndarray:
    wout = w0.copy()
    scores = np.zeros(len(lambdas))
    train = traininds[fold_i]
    test = testinds[fold_i]
    for j, lam in enumerate(lambdas):
        wout, _ = descent(
            wout,
            A[train],
            I[train],
            sigma[train],
            c[train],
            b[train],
            Aeq,
            beq,
            B,
            float(lam),
            opttol,
            steptol,
        )
        pred = c[test] * (A[test] @ wout) + b[test]
        tmp = (I[test] - pred) / sigma[test]
        scores[j] = 0.5 * float(np.mean(tmp**2))
    return scores


def mapsi(
    data: MapsiData,
    opts: MapsiOptions,
    A: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    run_mcmc: bool = False,
    cylinder_RL: tuple[float, float] | None = None,
) -> MapsiResult:
    """
    Full MAPSI pipeline: mesh → A → B → MCCV → MAP / +1SE weights.

    Parameters
    ----------
    cylinder_RL : optional (R, L)
        If provided, uses Numba-fused cylinder A assembly (much faster).
    """
    if rng is None:
        rng = np.random.default_rng()

    M = len(data.I)
    verts, simp = kurihara_mesh(opts.N)
    Nv = verts.shape[0]
    solver = "OSQP" if HAS_OSQP else "SLSQP"
    print(f"Kurihara mesh: N={opts.N}, verts={Nv}, tris={simp.shape[0]} (QP={solver})")

    print("Precomputing quadrature...")
    quad = precompute_triangle_quadrature(verts, simp, opts.n_sub)

    if A is None:
        print("Assembling kernel matrix A...")
        A = integrate_kernel_sphere(
            data.kernel,
            simp,
            verts,
            data.Q,
            opts.n_sub,
            n_jobs=opts.n_jobs,
            show_progress=True,
            quad_records=quad,
            cylinder_RL=cylinder_RL,
        )

    print("Assembling normalization Aeq...")
    Aeq = integrate_kernel_sphere(
        ones_kernel,
        simp,
        verts,
        0.0,
        opts.n_sub,
        n_jobs=1,
        quad_records=quad,
        constant_kernel=True,
    ).ravel()
    beq = 1.0

    w0 = np.ones(Nv) / float(Aeq.sum())

    print("Assembling regularization matrix B (sparse)...")
    B = integrate_spherical_square_gradient(verts, simp, n_jobs=opts.n_jobs, sparse_out=True)

    lambdas = opts.lambdas
    k = opts.folds
    print(f"MCCV: {k} folds × {len(lambdas)} lambdas...")

    perms = _crossval_inds(M, k, rng)
    train_size = int(np.ceil(opts.cvsplit * M))
    traininds = [np.sort(p[:train_size]) for p in perms]
    testinds = [np.sort(p[train_size:]) for p in perms]

    fold_scores = Parallel(n_jobs=opts.n_jobs)(
        delayed(_cv_fold)(
            i,
            lambdas,
            w0,
            traininds,
            testinds,
            A,
            data.I,
            data.sigma,
            data.c,
            data.b,
            Aeq,
            beq,
            B,
            opts.optimality,
            opts.steptol,
        )
        for i in range(k)
    )
    scores = np.vstack(fold_scores)

    mean_scores = scores.mean(axis=0)
    minlambdaind = int(np.argmin(mean_scores))
    minlambda = float(lambdas[minlambdaind])

    print(f"Optimal lambda = {minlambda:.6g}")
    w, _ = descent(
        w0, A, data.I, data.sigma, data.c, data.b, Aeq, beq, B, minlambda, opts.optimality, opts.steptol
    )

    threshold = mean_scores[minlambdaind] + scores[:, minlambdaind].std(ddof=0) / np.sqrt(k)
    se_candidates = np.where(mean_scores < threshold)[0]
    minlambdaindse = int(se_candidates[0]) if len(se_candidates) else minlambdaind
    minlambdase = float(lambdas[minlambdaindse])
    print(f"+1SE lambda = {minlambdase:.6g}")

    wse, _ = descent(
        w0, A, data.I, data.sigma, data.c, data.b, Aeq, beq, B, minlambdase, opts.optimality, opts.steptol
    )

    wcovse = None
    if run_mcmc:
        from .mcmc import mapsi_mcmc

        print("Running weight MCMC...")
        wcovse = mapsi_mcmc(A, wse, minlambdase, data, opts, verts=verts, simp=simp, Aeq=Aeq, B=B)

    return MapsiResult(
        w=w,
        wse=wse,
        verts=verts,
        simp=simp,
        lambdas=lambdas,
        scores=scores,
        minlambda=minlambda,
        minlambdase=minlambdase,
        A=A,
        Aeq=Aeq,
        B=B,
        wcovse=wcovse,
    )
